"""Exact Task40 capture evidence; a monitored diagnostic, never swept collision proof."""
import math

N_SUBSTEPS, SUBSTEP_S, HOLD = 4, 1/120, 15
FINGER_OPEN_DELTA_M = .006
CLEARANCE_LB_M = .010

def collision_gap_lower_bound(a,b):
    """Distance between conservative AABBs enclosing native collision points."""
    import numpy as np
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if any(v.ndim!=2 or v.shape[1]!=3 or len(v)<4 or not np.isfinite(v).all() for v in (a,b)):
        return None
    gaps=np.maximum(0,np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)))
    return float(np.linalg.norm(gaps))


def bounds_evidence(rows, door_completion):
    """Keep contact positives; this capture cannot certify reported contact negatives."""
    from benchmarks.b1k2026.evaluation.isaac_stage_backend import door_goal, DOOR_OPEN_STAGE
    expected=('start_rad','target_rad','tolerance_rad')
    if any(type(door_completion.get(k)) not in (float,int) for k in expected):
        raise ValueError('audited door completion not supplied')
    def open_ok(r):
        if type(r.get('open')) is not bool:raise ValueError('door state missing')
        return door_goal(DOOR_OPEN_STAGE,r,0,angle_rad=r['door_rad'],completion=door_completion)
    def result(code,release=None,end=None):
        return dict(state=code,release_candidate_frame=release,clearance_hold_end_frame=end,
                    scoped_withdrawal_observed=False,sleeping_contact_negatives_certified=False)
    def sampled(r):
        data=r.get('physical_substeps')
        return (isinstance(data,list) and len(data)==N_SUBSTEPS
                and all(isinstance(v,dict) and type(v.get('slot')) is int and v['slot']==i+1
                        and type(v.get('dt_s')) in (int,float)
                        and math.isclose(v['dt_s'],SUBSTEP_S,abs_tol=1e-7)
                        and type(v.get('finger_door_contact')) is bool
                        and type(v.get('forbidden_contact')) is bool for i,v in enumerate(data)))
    def geometry(r):
        values=[r.get('wrist_clearance_lb_m'),r.get('forearm_clearance_lb_m')]
        if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in values):
            return None
        return min(values)>=CLEARANCE_LB_M
    def interval(r):
        v=r.get('official_contact_interval')
        return v if isinstance(v,dict) and v.get('aligned_four_substeps') is True else {}
    def forbidden_positive(r):
        data=r.get('physical_substeps')
        return (interval(r).get('forbidden_contact') is True or isinstance(data,list)
                and any(isinstance(v,dict) and v.get('forbidden_contact') is True for v in data))
    if any(forbidden_positive(r) for r in rows):
        return result('forbidden_contact_observed')
    if (not rows or not all(sampled(r) and all(type(interval(r).get(k)) is bool for k in
            ('finger_door_contact','current_finger_door_contact','forbidden_contact')) for r in rows)):
        return result('substep_contact_coverage_unverified')
    last=door_completion.get('end_frame')
    if type(last) is not int:
        raise ValueError('audited door completion frame missing')
    held=[r for r in rows if last-HOLD<r['state_frame']<=last]
    if len(held)!=HOLD or not all(open_ok(r) for r in held):
        return result('original_open_hold_not_reproduced')
    # The physically measured starting contact must precede release. A finger
    # opening command (or an already-open hand) cannot satisfy this transition.
    prior=None; released=None; settled=None; streak=0
    for i,r in enumerate(rows):
        steps=r['physical_substeps'];official=interval(r)
        recontact=(official['finger_door_contact'] or official['current_finger_door_contact']
                   or any(v['finger_door_contact'] for v in steps))
        gap=r.get('finger_collision_gap_m')
        valid_gap=type(gap) in (int,float) and math.isfinite(gap)
        if released is None:
            if (i>=HOLD and all(open_ok(x) for x in rows[i-HOLD:i+1])
                    and steps[-1]['finger_door_contact']):
                if not valid_gap:return result('finger_gap_geometry_unverified')
                # Re-bind to the latest physically confirmed grasp/contact;
                # this keeps the reference gap pre-release.
                prior=r
            if prior is not None and not valid_gap:return result('finger_gap_geometry_unverified')
            if prior is None or recontact or gap-prior['finger_collision_gap_m']<FINGER_OPEN_DELTA_M:
                continue
            if not open_ok(r):return result('door_hold_lost_before_release')
            released=r['state_frame']
        if not open_ok(r):return result('door_hold_lost_after_release',released)
        if recontact:return result('finger_recontact_observed',released)
        g=geometry(r)
        if g is None:return result('geometry_clearance_unverified',released)
        streak=streak+1 if g else 0
        if streak>=HOLD and settled is None:settled=r['state_frame']
        if settled is not None and not g:return result('clearance_reentered_after_hold',released)
    if released is None:return result('no_measured_release')
    if settled is None:return result('withdrawal_clearance_unverified',released)
    # Raw patch counts omit sleeping bodies. The aggregate adds sleep carry,
    # but neither its zero nor matching slot counts proves complete capture:
    # the native contact API can catch a per-scene sample error and still
    # increment its global tally. Keep this a nominated event, never a pass.
    return result('sleeping_contact_negative_unverified',released,settled)


class PostStepCapture:
    """Observe exactly the native physics callbacks during ONE unmodified env.step."""
    def __init__(self,subscribe,read,official=None):
        self.active=False;self.rows=[];self.read=read;self.handle=None;self.official=official
        try:self.handle=subscribe(self.callback,pre_step=False,order=100)
        except (AttributeError,TypeError,RuntimeError):pass
    def callback(self,dt):
        if not self.active:return
        i=len(self.rows)
        if i>4:return
        try:
            dt=float(dt)
            if not math.isclose(dt,SUBSTEP_S,abs_tol=1e-7):raise ValueError('unexpected physics dt')
            finger,other=self.read(dt)
            if type(finger) is not bool or type(other) is not bool:
                raise ValueError('contact scope incomplete')
        except (KeyError,AttributeError,TypeError,RuntimeError,ValueError,IndexError):
            finger=other=None; dt=0.
        if self.official is not None:self.official.sample(i+1)
        self.rows.append(dict(slot=i+1,dt_s=dt,finger_door_contact=finger,forbidden_contact=other))
    def begin(self):
        self.rows=[];self.active=True
        if self.official is not None:self.official.begin()
    def end(self):
        self.active=False
        return list(self.rows)
    def official_interval(self):
        return self.official.end() if self.official is not None else None
    def close(self):
        self.active=False
        self.handle=None  # Carb subscription holder deregisters on destruction.


class NativeContactInterval:
    """Read only: tie OmniGibson's official carry-forward cache to one step."""
    def __init__(self,api,sim,scene,query):
        self.api=api;self.sim=sim;self.scene=scene;self.query=query
    def stamp(self):
        try:
            view=self.api._CONTACT_VIEW.get(self.scene)
            return (view,int(self.sim.current_time_step_index),int(self.api._PENDING_STEPS))
        except (AttributeError,KeyError,TypeError,RuntimeError,ValueError):
            return None,None,None
    def begin(self):
        self.before=self.stamp();self.slots=[];self.same_view=True
    def sample(self,slot):
        view,_,count=self.stamp()
        self.slots.append(count)
        self.same_view=self.same_view and view is self.before[0]
    def end(self):
        view,idx,after=self.stamp()
        try:consumed=int(self.api._N_STEPS_TORCH.item())
        except (AttributeError,TypeError,RuntimeError,ValueError):consumed=None
        initial,start,before=self.before
        aligned=bool(view is not None and view is initial and self.same_view
            and before==after==0 and self.slots==list(range(1,N_SUBSTEPS+1)) and consumed==N_SUBSTEPS
            and idx is not None and start is not None and idx-start==N_SUBSTEPS)
        receipt=dict(aligned_four_substeps=aligned,pending_before=before,
            pending_slots=list(self.slots),pending_after=after,native_consumed_slots=consumed,
            sim_physics_step_delta=idx-start if idx is not None and start is not None else None,
            finger_door_contact=None,forbidden_contact=None,current_finger_door_contact=None)
        if aligned:
            try:
                receipt['finger_door_contact'],receipt['forbidden_contact']=self.query(False)
                receipt['current_finger_door_contact'],_=self.query(True)
            except (AttributeError,KeyError,TypeError,RuntimeError,ValueError,IndexError):pass
        return receipt


def collision_finger_opening_reader(robot, native_wrist, fingers, expected_urdf_sha):
    """Measured opposing collision supports in the actual gripper body frame."""
    import hashlib
    import xml.etree.ElementTree as ET
    import numpy as np
    from benchmarks.b1k2026.evaluation.behavior_diagnostics import rotation
    from .behavior_capture import ASSETS, array, inner_support_center
    content=(ASSETS/'urdf/r1pro.urdf').read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected_urdf_sha:
        raise ValueError('finger joint URDF bytes differ')
    urdf=ET.fromstring(content); axes=[]; child_paths=set()
    for name in robot.finger_joint_names['right']:
        j=urdf.find(f"joint[@name='{name}']")
        if j is None or j.get('type')!='prismatic' or not np.allclose(
                [float(x) for x in j.find('origin').get('rpy','0 0 0').split()],0.):
            raise ValueError('unaudited finger joint or rotation')
        native=robot.joints[name];child=robot.links[j.find('child').get('link')]
        if (j.find('parent').get('link')!=native_wrist.name or
                str(native.body0)!=str(native_wrist.prim_path) or str(native.body1)!=str(child.prim_path)):
            raise ValueError('native finger joint topology differs')
        child_paths.add(str(child.prim_path));axes.append(array([float(x) for x in j.find('axis').get('xyz').split()]))
    if (child_paths!={str(f.prim_path) for f in fingers} or len(axes)!=2 or any(a.shape!=(3,) for a in axes)
            or not np.isclose(np.linalg.norm(axes[0]),1.) or not np.allclose(axes[0],-axes[1])):
        raise ValueError('native finger axes or links differ')
    axis=axes[0]
    def read():
        p,q=native_wrist.get_position_orientation();rot=rotation(array(q))
        clouds=[(array(f.collision_boundary_points_world)-array(p))@rot for f in fingers]
        low,high=sorted(clouds,key=lambda c:float(c.mean(axis=0)@axis))
        lower,_=inner_support_center(low,axis,'max');upper,_=inner_support_center(high,axis,'min')
        return float((upper-lower)@axis)
    return read


def pair_contact_reader(api, scene, allowed, forbidden):
    """Fresh patch counts from the pinned PhysX view. Coverage requires every pair."""
    import numpy as np
    current_view=None; pair_indices={}
    def directions(a,b):
        nonlocal current_view
        view=api._CONTACT_VIEW.get(scene)
        if view is not current_view:
            current_view=view;pair_indices.clear()
        key=(str(a.prim_path),str(b.prim_path))
        if key in pair_indices:return pair_indices[key]
        found=[]
        for x,y in ((a,b),(b,a)):
            r=api.get_contact_row_indices(scene,{x}).detach().cpu().tolist()
            c=api.get_contact_col_indices(scene,{y}).detach().cpu().tolist()
            if len(r)==len(c)==1:found.append((int(r[0]),int(c[0])))
        pair_indices[key]=found
        return found
    def read(dt):
        # Accessed only inside a genuine post-step callback, never reuse the
        # post-control current_only cache or infer missing matrices from zeros.
        view=api._CONTACT_VIEW.get(scene)
        if view is None or not allowed or not forbidden:return None,None
        pairs=[directions(a,b) for a,b in allowed+forbidden]
        if any(not x for x in pairs):return None,None
        # Runtime contract of Isaac 5.1 RigidContactView.get_contact_data():
        # force/point/normal/separation buffers, then pair counts and offsets.
        force,points,normal,sep,counts,starts=view.get_contact_data(dt=dt)
        n=counts.detach().cpu().numpy(); starts=starts.detach().cpu().numpy()
        cap=len(force)
        if (n.ndim!=2 or n.dtype.kind not in 'ui' or starts.dtype.kind not in 'ui' or starts.shape!=n.shape
                or np.any(n<0) or np.any(starts[n>0]<0) or n.sum()>=cap
                or np.any(starts[n>0]+n[n>0]>cap)):
            return None,None
        flags=[any(int(n[i,j])>0 for i,j in lookup) for lookup in pairs]
        return bool(any(flags[:len(allowed)])),bool(any(flags[len(allowed):]))
    def official(current_only):
        if (not allowed or not forbidden or scene not in api._CONTACT_MATRIX
                or scene not in api._CURRENT_CONTACT_MATRIX):
            return None,None
        pair_paths=lambda a,b:frozenset((str(a.prim_path),str(b.prim_path)))
        sets=[allowed,forbidden]
        raw_pairs=[*allowed,*forbidden]
        covered={pair_paths(a,b) for a,b in raw_pairs if directions(a,b)}
        links={link for pair in raw_pairs for link in pair}
        observed={frozenset(pair) for pair in api.get_contact_pairs(
            scene,links,links,current_only=current_only)}
        def flag(pairs):
            wanted={pair_paths(a,b) for a,b in pairs}
            return True if observed&wanted else False if wanted<=covered else None
        return tuple(flag(pairs) for pairs in sets)
    return read,official
