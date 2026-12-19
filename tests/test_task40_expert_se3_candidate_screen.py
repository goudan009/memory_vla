
"""Synthetic-only proof of the measured base map and closed screening gates."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.b1k2026.simulation import expert_se3_candidate_screen as s

def rz(x):
    c,y=np.cos(x),np.sin(x)
    return np.array([[c,-y,0.],[y,c,0.],[0.,0.,1.]])

def rx(x):
    c,y=np.cos(x),np.sin(x)
    return np.array([[1.,0.,0.],[0.,c,-y],[0.,y,c]])

def ry(x):
    c,y=np.cos(x),np.sin(x)
    return np.array([[c,0.,y],[0.,1.,0.],[-y,0.,c]])


class Toy:
    base_cap=np.array([.75,.75,1.])
    velocity=np.ones(18)
    lower=-2.*np.ones(18)
    upper=2.*np.ones(18)

    def fk(self,q):
        R=rz(q[2])
        p_local=np.array([[.2+q[4],.3+q[3],.85+q[5]],[.3+q[4],-.24+q[3],.9+q[5]]])
        J=np.zeros((2,6,21))
        for h in range(2):
            J[h,:3,3]=R[:,1]
            J[h,:3,4]=R[:,0]
            J[h,:3,5]=R[:,2]
        return p_local@R.T+np.r_[q[:2],0.], np.stack((R,R)), J.reshape(12,21)


def record(*,jump=False,orientation_fault=False):
    a,b=s._FIXED
    y=np.zeros(s._N+1)
    u=np.linspace(0.,1.,b-a+1)
    y[a:b+1]=.06*np.sin(np.pi*u)**2
    if jump:
        y[1:]+=.03
    vy=np.r_[0.,np.diff(y)/s._DT]
    toy=Toy();rows=[]
    for i in range(s._N+1):
        q=np.r_[0.,y[i],0.,-y[i],np.zeros(17)]
        p,R,_=toy.fk(q)
        Q=np.array([[0.,1.,0.,0.],[0.,1.,0.,0.]])
        if orientation_fault and i==231:
            Q[1]=[np.sin(.05),0.,0.,np.cos(.05)]
        row=dict(state_index=i,after_action_index=779+i if i else None,
            base_world_xyz_xyzw=[0.,y[i],0.,0.,0.,0.,1.],
            joint_position=q[3:].tolist(),joint_velocity=np.r_[-vy[i],np.zeros(17)].tolist(),
            world_two_tcp=np.column_stack((p,Q)).tolist(),
            gripper_targets=[0.,-1.] if i else None)
        rows.append(row)
    return toy,rows,y


class Screen(unittest.TestCase):
    def test_numeric_prereq_exercises_solver_before_consumer(self):
        self.assertTrue(s.ensure_cpu_ready())

    def test_full_se3_map_rotate_joints_and_hold_world_shift(self):
        model=Toy();q=np.zeros((1,21));q[0,:3]=[1.2,-.4,.51]
        base=np.array([[1.2,-.4,.02]])
        u=rz(.51)@ry(.055)@rx(.036)
        f=s._FK(model,q,base,np.array([u]),np)
        p,R,J=f.pose(0,q[0],jacobian=True)
        expected=base[0]+np.array([[.2,.3,.85],[.3,-.24,.9]])@u.T
        np.testing.assert_allclose(p,expected,atol=1.e-12)
        np.testing.assert_allclose(R[1],u@np.diag([-1.,1.,-1.]),atol=1.e-12)
        self.assertFalse(np.allclose(R[1],np.diag([-1.,1.,-1.])@u))
        q2=q[0].copy();q2[3]+=1.e-6
        later,_=f.pose(0,q2)
        np.testing.assert_allclose((later-p)/1.e-6,J.reshape(2,6,18)[:,:3,0],atol=1.e-8)
        move=q[0].copy();move[0]+=.01;move[1]-=.03
        after,after_R=f.pose(0,move)
        np.testing.assert_allclose(after-p,np.array([[.01,-.03,0.]]*2),atol=1.e-12)
        np.testing.assert_allclose(after_R,R,atol=1.e-12)

    def test_missing_preframe_bad_index_or_wrong_reference_reject(self):
        model,rows,_=record()
        self.assertEqual(s.screen_measured_se3(model,rows[1:])["reason"],"frozen_window_or_samples")
        bad=copy.deepcopy(rows);bad[231]["after_action_index"]+=1
        self.assertEqual(s.screen_measured_se3(model,bad)["reason"],"missing_or_reordered_state")
        bad=copy.deepcopy(rows);bad[231]["world_two_tcp"][1][0]+=.02
        got=s.screen_measured_se3(model,bad)
        self.assertEqual(got["state"],"baseline_rejected")
        self.assertAlmostEqual(got["coordinate_baseline"]["right"]["peak_position_m"],.02)
        model,failed,_=record(orientation_fault=True)
        self.assertEqual(s.screen_measured_se3(model,failed)["state"],"baseline_rejected")

    def test_fd_keeps_pre_to_first_action_even_when_later_static(self):
        q=np.zeros((430,21));q[1:,1]=.03
        fd=s._fd(q,np)
        self.assertAlmostEqual(fd[0,1],.9)
        np.testing.assert_equal(fd[1:,1],0.)
        foo=s._speed_summary(fd,np.r_[.75,.75,1.,np.ones(18)],np,s._scopes(np))
        self.assertAlmostEqual(foo["full"]["peak21"],1.2)
        self.assertEqual(foo["outside"]["peak21_action"],0)
        self.assertEqual(foo["full"]["peak21_channel"],"body_vy")

    def test_single_known_smooth_lateral_profile_enters_candidate_only(self):
        model,rows,y=record()
        a,b=s._FIXED
        with patch.object(s,"_basis",return_value=-.25*y[a:b+1]) as solver:
            out=s.screen_measured_se3(model,rows)
        solver.assert_called_once()
        self.assertEqual(out["inputs"]["fixed_state_endpoints"],[167,425])
        self.assertEqual(out["inputs"]["scoring_action_window"],[197,395])
        self.assertEqual(out["state"],"kinematic_candidate_only",out)
        self.assertLess(out["candidate_fd"]["pull"]["peak21"],out["required"]["max_rated_21"])
        self.assertLess(out["candidate_pose"]["right"]["peak_position_m"],.001)
        self.assertFalse(out["collision_evidence"] or out["authorize_simulation_followup"])
        self.assertEqual(len(out["candidate_sha256"]),64)
        for field in ('"q"','"gripper_targets"','"world_two_tcp"','"rows"','"knots"'):
            self.assertNotIn(field,json.dumps(out))

    def test_first_action_overspeed_cannot_pass_after_the_same_candidate(self):
        model,rows,y=record(jump=True)
        a,b=s._FIXED
        with patch.object(s,"_basis",return_value=-.25*(y[a:b+1]-y[a])):
            out=s.screen_measured_se3(model,rows)
        self.assertEqual(out["state"],"rate_rejected")
        self.assertEqual(out["candidate_fd"]["full"]["peak21_action"],0)
        self.assertAlmostEqual(out["candidate_fd"]["full"]["peak21"],1.2)

    def test_outside_peak_or_joint_p95_increase_rejected(self):
        ref={k:dict(peak21=.5,p95_21=.45,peak18=.4,p95_18=.35) for k in ("full","pull","outside")}
        test=copy.deepcopy(ref);test["pull"]["peak21"]=.25
        self.assertTrue(s._guard_speed(test,ref))
        test["outside"]["peak21"]=.6
        self.assertFalse(s._guard_speed(test,ref))
        test["outside"]["peak21"]=.5;test["pull"]["p95_18"]=.36
        self.assertFalse(s._guard_speed(test,ref))

    def test_net_interval_and_actual_numpy_projection(self):
        count=258
        basis,_=s._clamped_basis(count+1,np)
        shape=basis@np.array([0.,0.,.04,-.04,0.,0.])
        native=np.column_stack((np.zeros(count),30.*np.diff(shape)))
        slope=np.tile([0.,30.],(count,1))
        limit=np.full((count,2),.9*np.abs(native[:,1]).max())
        good=s._net(native,slope,limit,np,167)
        self.assertTrue(good["possible"],good)
        shift=s._basis(native,slope,limit,np)
        self.assertIsNotNone(shift)
        self.assertLessEqual(np.max(np.abs(native+np.diff(shift)[:,None]*slope)),limit[0,1]+1.e-8)
        impossible=s._net(np.column_stack((np.full(count,2.),native[:,1])),slope,limit,np,167)
        self.assertFalse(impossible["possible"])
        self.assertEqual(impossible["first_blocked_action"],167)

    def test_projection_budget_exhaustion_is_not_a_scientific_rejection(self):
        model,rows,_=record()
        with patch.object(s,"_basis",return_value=None):
            o=s.screen_measured_se3(model,rows)
        self.assertEqual(o["state"],"candidate_analysis_error")
        self.assertEqual(o["reason"],"fixed_spline_feasibility_unresolved")
        self.assertTrue(o["net"]["possible"])
        self.assertNotIn("candidate_pose",o)

    def test_numeric_joint_failure_is_not_geometric_rejection(self):
        model,rows,y=record()
        a,b=s._FIXED
        with patch.object(s,"_basis",return_value=-.25*y[a:b+1]), \
             patch.object(np.linalg,"solve",side_effect=np.linalg.LinAlgError("must_not_leak")):
            o=s.screen_measured_se3(model,rows)
        self.assertEqual(o["state"],"candidate_analysis_error")
        self.assertEqual(o["reason"],"joint_solve_rank")
        self.assertNotIn("must_not_leak",json.dumps(o))

    def test_clamped_cubic_matches_all_eight_knot_values_and_endpoint_slope(self):
        Y,_=s._clamped_basis(7001,np)
        np.testing.assert_allclose(Y[::1000],np.eye(8)[:,1:-1],atol=1.e-12)
        # Four-point stencil is exact for each endpoint's cubic segment.
        for Z in (Y,Y[::-1]):
            derivative=(-11*Z[0]+18*Z[1]-9*Z[2]+2*Z[3])*(7000/6)
            np.testing.assert_allclose(derivative,0.,atol=1.e-8)

    def test_preframe_kept_for_fd_not_scored_pose_peak(self):
        model,rows,y=record()
        rows[0]["world_two_tcp"][1][0]+=.03
        a,b=s._FIXED
        with patch.object(s,"_basis",return_value=-.25*y[a:b+1]):
            o=s.screen_measured_se3(model,rows)
        self.assertEqual(o["state"],"kinematic_candidate_only")
        self.assertGreaterEqual(o["coordinate_baseline"]["right"]["peak_position_state"],1)
        self.assertAlmostEqual(o["coordinate_baseline"]["right"]["peak_position_m"],0.)

    def test_rotation_angle_and_principal_log_are_convention_consistent(self):
        angles=s._angle(np.stack((ry(0.),ry(.25),ry(np.pi))),np)
        np.testing.assert_allclose(angles,[0.,.25,np.pi],atol=1.e-12)
        np.testing.assert_allclose(s._log(ry(.25),np),[0.,.25,0.],atol=1.e-12)
        with self.assertRaises(s._Stop) as e:
            s._log(ry(np.pi),np)
        self.assertEqual(e.exception.state,"candidate_analysis_error")
        q=np.array([.5,.5,.5,.5])
        np.testing.assert_allclose(s._quat_matrix(q,np),s._quat_matrix(-q,np))

    def test_numeric_preflight_fails_closed_when_projection_unavailable(self):
        with patch.object(s,"_project_to_halfspaces",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"before any simulator step"):
                s.ensure_cpu_ready()

    def test_no_scipy_dependency_in_source_or_result(self):
        import inspect
        self.assertNotIn("scipy",inspect.getsource(s).lower())
        self.assertNotIn("import torch",inspect.getsource(s).lower())
