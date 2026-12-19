
"""Single preregistered expert SE(3) lateral screen. In-memory, CPU, no I/O."""

import hashlib
import math

_N=429
_PULL=(197,395)
_FIXED=(167,425)  # state indices (pre state + 429 post states)
_PAD=30
_DT=1./30.
_TOL_P=.015
_TOL_R=.08
_GAIN=.1
_MAX_SHIFT=.08
_KNOTS=8
_LEGACY_CAP=.26093923662672674
_SPEED_EPS=1.e-8
_BASIS_EPS=1.e-9
_NAMES=("body_vx","body_vy","body_wz",
        *[f"torso_joint{i}" for i in range(1,5)],
        *[f"{a}_arm_joint{i}" for a in ("left","right") for i in range(1,8)])
_HANDS=("left","right")


class _Stop(ValueError):
    def __init__(self,state,reason):
        super().__init__(reason)
        self.state=state
        self.reason=reason


def _require(ok,state,reason):
    if not ok:
        raise _Stop(state,reason)


def _array(value,shape,np):
    arr=np.asarray(value,dtype=float)
    _require(arr.shape==shape and np.isfinite(arr).all(),
             "input_rejected","shape_or_nonfinite")
    return arr


def _rotation_quat(raw,np,Rotation):
    _require(np.max(np.abs(np.linalg.norm(raw,axis=-1)-1.))<=1.e-3,
             "input_rejected","quaternion_norm")
    return Rotation.from_quat(raw.reshape(-1,4)).as_matrix().reshape(raw.shape[:-1]+(3,3))


def _record(samples,pull,model,np,Rotation):
    _require(tuple(pull)==_PULL and isinstance(samples,(list,tuple)) and len(samples)==_N+1,
             "input_rejected","frozen_window_or_samples")
    _require(all(isinstance(r,dict) and type(r.get("state_index")) is int and r["state_index"]==i
                 and r.get("after_action_index")==((779+i) if i else None)
                 and "after_action_index" in r
                 and (i==0 or type(r["after_action_index"]) is int)
                 for i,r in enumerate(samples)),
             "input_rejected","missing_or_reordered_state")
    _require("gripper_targets" in samples[0] and samples[0]["gripper_targets"] is None,
             "input_rejected","gripper_preframe")
    fingers=_array([r["gripper_targets"] for r in samples[1:]],(_N,2),np)
    _require(np.max(abs(fingers))<=1.00001,"input_rejected","gripper_command_range")
    base=_array([r["base_world_xyz_xyzw"] for r in samples],(_N+1,7),np)
    j=_array([r["joint_position"] for r in samples],(_N+1,18),np)
    dj=_array([r["joint_velocity"] for r in samples],(_N+1,18),np)
    eef=_array([r["world_two_tcp"] for r in samples],(_N+1,2,7),np)
    measured_R=_rotation_quat(base[:,3:],np,Rotation)
    eef_R=_rotation_quat(eef[:,:,3:],np,Rotation)
    _require(np.all(np.hypot(measured_R[:,0,0],measured_R[:,1,0])>1.e-6),
             "input_rejected","degenerate_base_yaw")
    yaw=np.arctan2(measured_R[:,1,0],measured_R[:,0,0])
    q=np.column_stack((base[:,:2],yaw,j))
    rated=np.r_[_array(model.base_cap,(3,),np),_array(model.velocity,(18,),np)]
    _require(np.max(abs(rated[:3]-np.array([.75,.75,1.])))<=_SPEED_EPS and np.all(rated>0.),
             "input_rejected","incorrect_ratings")
    lower,upper=_array(model.lower,(18,),np),_array(model.upper,(18,),np)
    _require(np.all(lower<upper),"input_rejected","invalid_joint_bounds")
    _require((j>=lower-_SPEED_EPS).all() and (j<=upper+_SPEED_EPS).all(),
             "baseline_rejected","measured_joint_limits")
    return q,base[:,:3],measured_R,dj,eef[:,:,:3],eef_R,rated,lower,upper,fingers


class _FK:
    """R1Pro planar chain lifted using every measured native base transform."""
    def __init__(self,model,q,base,r,np):
        self.model,self.q,self.base,self.np=model,q,base,np
        w=q[:,2];c=np.cos(w);s=np.sin(w);z=np.zeros_like(w);o=np.ones_like(w)
        yaw=np.stack((c,-s,z,s,c,z,z,z,o),axis=1).reshape(-1,3,3)
        self.A=r @ yaw.swapaxes(-1,-2)
        self.eef=np.diag([-1.,1.,-1.])

    def pose(self,i,qprime,jacobian=False):
        np=self.np
        p,r,J=self.model.fk(qprime)
        if p.shape!=(2,3) or r.shape!=(2,3,3):
            raise _Stop("input_rejected","fk_model_shape")
        frame=self.A[i]
        xy=qprime[:2]-self.q[i,:2]
        origin=self.base[i]+np.r_[xy,0.]
        out_p=origin+(p-np.r_[qprime[:2],0.])@frame.T
        out_R=(frame@r)@self.eef
        if not jacobian:
            return out_p,out_R
        # Body x/y are fixed by the spline; ONLY 18 waist/arm columns used.
        j=np.asarray(J)[:,3:].reshape(2,2,3,18)
        angular_and_linear=(frame@j).reshape(12,18)
        return out_p,out_R,angular_and_linear


def _fd(q,np):
    # One row per ACTUAL action: state 0→1 is included, never prepend dummy zero.
    d=np.diff(q,axis=0)
    yaw=np.arctan2(np.sin(d[:,2]),np.cos(d[:,2]))
    h=.5*yaw
    mid=q[:-1,2]+h
    den=np.sinc(h/np.pi)
    c,s=np.cos(mid),np.sin(mid)
    x=(c*d[:,0]+s*d[:,1])/den
    y=(-s*d[:,0]+c*d[:,1])/den
    d[:,:3]=np.column_stack((x,y,yaw))
    return d/_DT


def _speed(v,rated,idx,np):
    u=np.abs(v[idx])/rated
    a,j=np.unravel_index(int(np.argmax(u)),u.shape)
    g=u[:,3:];b,k=np.unravel_index(int(np.argmax(g)),g.shape)
    return dict(peak21=float(u[a,j]),p95_21=float(np.quantile(u.max(axis=1),.95)),
                peak18=float(g[b,k]),p95_18=float(np.quantile(g.max(axis=1),.95)),
                peak21_channel=_NAMES[j],peak21_action=int(idx[a]),
                peak18_channel=_NAMES[k+3],peak18_action=int(idx[b]))


def _scopes(np):
    lo,hi=_PULL
    return dict(pull=np.arange(lo,hi),
                outside=np.r_[np.arange(0,lo),np.arange(hi,_N)],
                full=np.arange(_N))


def _speed_summary(v,rated,np,scopes):
    return {k:_speed(v,rated,idx,np) for k,idx in scopes.items()}


def _pose_summary(fk,q,targets,rots,np,Rotation):
    found=[fk.pose(i,r) for i,r in enumerate(q)]
    pos=np.asarray([p for p,R in found])
    new=np.asarray([R for p,R in found])
    _require(np.isfinite(pos).all() and np.isfinite(new).all(),"input_rejected","fk_nonfinite")
    e=np.linalg.norm(pos-targets,axis=2)
    R=new@rots.swapaxes(-1,-2)
    o=Rotation.from_matrix(R.reshape(-1,3,3)).magnitude().reshape(_N+1,2)
    result={}
    for j,k in enumerate(_HANDS):
        a,b=int(np.argmax(e[:,j])),int(np.argmax(o[:,j]))
        result[k]=dict(peak_position_m=float(e[a,j]),peak_position_state=a,
                       peak_orientation_rad=float(o[b,j]),peak_orientation_state=b)
    return result


def _pose_pass(result):
    return all(a["peak_position_m"]<=_TOL_P and a["peak_orientation_rad"]<=_TOL_R
               for a in result.values())


def _perstep_bounds(v,sensitivity,absolute,np):
    zero=np.abs(sensitivity)<1.e-12
    denominator=np.where(zero,1.,sensitivity)
    endpoints0=(-absolute-v)/denominator
    endpoints1=(absolute-v)/denominator
    lo=np.where(zero,-np.inf,np.minimum(endpoints0,endpoints1)).max(axis=1)
    hi=np.where(zero,np.inf,np.maximum(endpoints0,endpoints1)).min(axis=1)
    invalid=np.flatnonzero((lo>hi+_BASIS_EPS) | np.any(zero&(np.abs(v)>absolute+_BASIS_EPS),axis=1))
    return lo,hi,invalid


def _net(v,sensitivity,absolute,np,a):
    lo,hi,bad=_perstep_bounds(v,sensitivity,absolute,np)
    if len(bad):
        return dict(possible=False,interval_m=None,empty_actions=int(len(bad)),
                    first_blocked_action=a+int(bad[0]))
    left,right=math.fsum(lo),math.fsum(hi)
    return dict(possible=bool(left<=_BASIS_EPS and right>=-_BASIS_EPS),interval_m=[left,right],
                empty_actions=0,first_blocked_action=None)


def _basis(v,slope,limit,np,CubicSpline,linprog):
    n=len(v)+1;k=_KNOTS-2
    knots=np.linspace(0.,1.,_KNOTS)
    x=np.linspace(0.,1.,n)
    spline=CubicSpline(knots,np.eye(_KNOTS)[:,1:-1],bc_type="clamped")
    curve=spline(x);curve[0]=curve[-1]=0.
    change=(np.diff(curve,axis=0)[:,None,:]*slope[:,:,None]).reshape(-1,k)
    rough=np.concatenate((spline(x,2)/n,.01*np.eye(k)),axis=0)
    m=len(rough)
    combine=lambda z:np.column_stack((z,np.zeros((len(z),m))))
    A=np.concatenate((combine(change),combine(-change),combine(curve),combine(-curve),
                      np.column_stack((rough,-np.eye(m))),
                      np.column_stack((-rough,-np.eye(m)))),axis=0)
    b=np.r_[(limit-v).ravel(),(limit+v).ravel(),np.full(2*n,_MAX_SHIFT),np.zeros(2*m)]
    result=linprog(np.r_[np.zeros(k),np.ones(m)],A_ub=A,b_ub=b,
                   method="highs",bounds=[(-_MAX_SHIFT,_MAX_SHIFT)]*k+[(0.,None)]*m,
                   options={"primal_feasibility_tolerance":1.e-9})
    if not result.success or not np.isfinite(result.x).all():
        return None
    return curve@result.x[:k]


def _limit_slope_for_frozen_xy(q,axis,a,b,np):
    yaw=q[a:b+1,2]
    dh=.5*np.arctan2(np.sin(np.diff(yaw)),np.cos(np.diff(yaw)))
    phi=yaw[:-1]+dh
    c,s=np.cos(phi),np.sin(phi)
    scale=(_DT*np.sinc(dh/np.pi))[:,None]
    return np.column_stack((c*axis[0]+s*axis[1],-s*axis[0]+c*axis[1]))/scale


def _ik(fk,base,shift,axis,want_p,want_R,lower,upper,np,Rotation):
    q=base.copy()
    scale=np.tile([1.,1.,1.,.25,.25,.25],2)
    a,b=_FIXED
    last=np.zeros(18)
    for i in range(a+1,b):
        delta=float(shift[i-a])
        # Only in the declared interior. Preserve exact boundaries even if the
        # measured FK fits under a nonzero residual rather than exactly.
        if abs(delta)<=1.e-10:
            last=np.zeros(18)
            continue
        y=base[i].copy();y[:2]+=axis*delta
        y[3:]=np.clip(y[3:]+last,lower,upper)
        for _ in range(20):
            p,R,J=fk.pose(i,y,jacobian=True)
            p_error=want_p[i]-p
            r_error=Rotation.from_matrix(want_R[i]@R.swapaxes(-1,-2)).as_rotvec()
            if abs(p_error).max()<=1.e-5 and abs(r_error).max()<=5.e-5:
                break
            e=np.column_stack((p_error,r_error)).reshape(12)*scale
            J=J*scale[:,None]
            try:
                d=J.T@np.linalg.solve(J@J.T+1.e-6*np.eye(12),e)
            except np.linalg.LinAlgError:
                raise _Stop("ik_rejected","joint_solve_rank") from None
            _require(np.isfinite(d).all(),"ik_rejected","joint_solve_nonfinite")
            y[3:]=np.clip(y[3:]+np.clip(d,-.03,.03),lower,upper)
        p,R=fk.pose(i,y)
        er=Rotation.from_matrix(want_R[i]@R.swapaxes(-1,-2)).magnitude()
        if np.linalg.norm(want_p[i]-p,axis=1).max()>_TOL_P or er.max()>_TOL_R:
            raise _Stop("ik_rejected","bounded_continuation_pose_fail")
        q[i]=y
        last=y[3:]-base[i,3:]
    return q


def _guard_speed(candidate,original):
    for scope in ("pull","outside","full"):
        # Compare like for like (candidate and expert FD). Native observed
        # velocities occur only in the separate target and baseline evidence.
        for field in ("peak18","p95_18","p95_21"):
            if candidate[scope][field]>original[scope][field]+_SPEED_EPS:
                return False
        if scope!="pull" and candidate[scope]["peak21"]>original[scope]["peak21"]+_SPEED_EPS:
            return False
    return True



def ensure_cpu_ready():
    """Fail before calling a simulator if the local numeric runtime cannot solve."""
    try:
        import numpy as np
        from scipy.interpolate import CubicSpline
        from scipy.optimize import linprog
        from scipy.spatial.transform import Rotation
        result=linprog([1.],bounds=[(1.,2.)],method="highs")
        spline=CubicSpline([0.,1.],[0.,1.])
        if (not result.success or abs(float(result.x[0])-1.)>1.e-9
                or abs(float(spline(.5))-.5)>1.e-9 or
                abs(float(Rotation.from_quat([0.,0.,0.,1.]).magnitude()))>1.e-9
                or not np.isfinite(result.x).all()):
            raise RuntimeError("numeric prerequisite check failed")
    except (ImportError,OSError,RuntimeError,TypeError,ValueError,ArithmeticError):
        raise RuntimeError("fixed numeric runtime unavailable before any simulator step") from None
    return True


def screen_measured_se3(model,sample_rows,*,pull=_PULL):
    """Read only same-process, verified expert samples (identity checked by caller).

    Returns only bounded aggregate fields. This is NOT a collision, grasp,
    contact, actuator-command or native physical validation. Never releases
    a simulator followup. Candidate hash is for internal traceability only.
    """
    report=dict(collision_evidence=False,authorize_simulation_followup=False)
    try:
        import numpy as np
        from scipy.interpolate import CubicSpline
        from scipy.optimize import linprog
        from scipy.spatial.transform import Rotation
    except ImportError:
        return dict(report,state="dependencies_unavailable",reason="registered_numeric_runtime_missing")
    try:
        q,base,rotation,dj,p_goal,r_goal,rated,lower,upper,fingers=_record(sample_rows,pull,model,np,Rotation)
        lo,hi=_PULL;a,b=_FIXED
        report["inputs"]=dict(samples=_N+1,actions=_N,scoring_action_window=[lo,hi],
                              fixed_state_endpoints=[a,b])
        fk=_FK(model,q,base,rotation,np)
        position=_pose_summary(fk,q,p_goal,r_goal,np,Rotation)
        report["coordinate_baseline"]=position
        _require(_pose_pass(position),"baseline_rejected","measured_se3_does_not_reproduce_two_hands")
        initial_fd=_fd(q,np)
        initial_native=np.column_stack((initial_fd[:,:3],dj[1:]))
        scopes=_scopes(np)
        measured=_speed_summary(initial_fd,rated,np,scopes)
        native=_speed_summary(initial_native,rated,np,scopes)
        report.update(baseline_fd=measured,baseline_native=native)
        rel=(1.-_GAIN)*min(measured["pull"]["peak21"],native["pull"]["peak21"])
        target=min(rel,_LEGACY_CAP)
        _require(target>_BASIS_EPS,"budget_rejected","nonpositive_measured_speed_reference")
        report["required"]=dict(max_rated_21=target,old_absolute_cap=_LEGACY_CAP,new_relative_cap=rel)

        # Variables are ONLY world lateral offset increments over actions
        # 167..424. Every other action, including 0 and the boundary, is
        # checked in the final full-record gate.
        yaw=q[lo,2]
        axis=np.array([-math.sin(yaw),math.cos(yaw)])
        caps=np.full(b-a,min(1.,measured["outside"]["peak21"]))
        caps[lo-a:hi-a]=target
        body=initial_fd[a:b,:3].copy()
        yaw_reject=np.flatnonzero(np.abs(body[:,2])/rated[2]>caps+_SPEED_EPS)
        _require(len(yaw_reject)==0,"budget_rejected","frozen_yaw_exceeds_cap")
        body=body[:,:2]
        slope=_limit_slope_for_frozen_xy(q,axis,a,b,np)
        limit=caps[:,None]*rated[None,:2]
        net=_net(body,slope,limit+_BASIS_EPS,np,a)
        report["net"]=net
        _require(net["possible"],"budget_rejected","net_endpoint_budget_empty")
        shift=_basis(body,slope,limit,np,CubicSpline,linprog)
        if shift is None:
            raise _Stop("spline_rejected","single_eight_knot_family_infeasible")
        max_shift=float(np.max(np.abs(shift)))
        report["max_lateral_m"]=max_shift
        _require(len(shift)==b-a+1 and np.isfinite(shift).all() and
                 abs(shift[0])<=_BASIS_EPS and abs(shift[-1])<=_BASIS_EPS and
                 1.e-6<max_shift<=_MAX_SHIFT+_BASIS_EPS,
                 "spline_rejected","invalid_or_zero_bounded_lateral_curve")

        candidate=_ik(fk,q,shift,axis,p_goal,r_goal,lower,upper,np,Rotation)
        _require(np.isfinite(candidate).all() and (candidate[:,3:]>=lower-_SPEED_EPS).all()
                 and (candidate[:,3:]<=upper+_SPEED_EPS).all()
                 and np.array_equal(candidate[:a+1],q[:a+1]) and np.array_equal(candidate[b:],q[b:])
                 and np.array_equal(candidate[:,2],q[:,2]),
                 "pose_rejected","endpoint_yaw_or_joint_envelope")
        candidate_pose=_pose_summary(fk,candidate,p_goal,r_goal,np,Rotation)
        report["candidate_pose"]=candidate_pose
        _require(_pose_pass(candidate_pose),"pose_rejected","nonlinear_two_hand_gate_failed")
        tested=_speed_summary(_fd(candidate,np),rated,np,scopes)
        report["candidate_fd"]=tested
        _require(tested["pull"]["peak21"]<=target+_SPEED_EPS and tested["full"]["peak21"]<=1.+_SPEED_EPS,
                 "rate_rejected","required_reduction_or_full_rate_bound")
        _require(_guard_speed(tested,measured),"rate_rejected","no_worsening_gate")
        # Include immutable in-memory gripper targets in the digest but never
        # synthesize or expose new gripper commands.
        h=hashlib.sha256(np.asarray(candidate,dtype="<f8").tobytes(order="C"))
        h.update(np.asarray(fingers,dtype="<f8").tobytes(order="C"))
        report["candidate_sha256"]=h.hexdigest()
        return dict(report,state="kinematic_candidate_only",reason="physical_contact_clearance_unverified")
    except _Stop as exc:
        return dict(report,state=exc.state,reason=exc.reason)
    except (ValueError,TypeError,ImportError,KeyError,IndexError,ArithmeticError,RuntimeError,AttributeError):
        # Fixed label only. Do not emit raw exceptions or trace arrays.
        return dict(report,state="input_rejected",reason="malformed_numeric_inputs")
