"""Task40 v1: privileged, client-only local collision mitigation (not a safety guarantee).

Units are metres, radians and one physical 1/30 s tick. Boxes are world AABBs;
negative clearance inside uses the nearest exit face, not an unsigned distance.
The robot is approximated by spheres, not its complete mesh or swept volume.
"""
from collections import Counter
from dataclasses import dataclass
import math
from time import perf_counter_ns

import numpy as np

from .recovery_controller import ACT, IDENTITY, NAMES, R1Kinematics, _array, _rotation, _skew, _vector
from .spatial_truth import recorded_kind, runtime_joint_names, task40_scope_objects

SAFE, ACTIVATE, LOCAL = .02, .06, 2.
CORRECTION_CAP = .45  # fraction of one URDF-rated step about the VLA command
SIDES = ("left", "right")
# link, link-frame reference (m), radius (m). Gripper sphere covers distal fingers;
# camera and gripper have separate masks even on the same kinematic branch.
SPHERES = (
    *(("base_link", (x,y,.19), .18) for x in (.16,-.17) for y in (.13,-.13)),
    ("torso_link1", (0.,0.,.18), .14), ("torso_link2", (0.,0.,.15), .13),
    *((f"{s}_{link}", offset, radius) for s in SIDES for link,offset,radius in (
        ("arm_link4", (0.,0.,-.035), .075), ("arm_link5", (0.,0.,-.075), .065),
        ("arm_link6", (0.,0.,0.), .06), ("realsense_link", (0.,0.,0.), .055),
        ("gripper_link", (0.,0.,-.06), .065))),
)
NAMES_CP = tuple(row[0] for row in SPHERES)
RADII = np.array([row[2] for row in SPHERES])
HANDS = np.array([NAMES_CP.index(s+"_gripper_link") for s in SIDES])
OFFSETS = np.array([row[1] for row in SPHERES])


class WholeBodyModel(R1Kinematics):
    """Verified URDF tree, shared torso FK; Jacobians differentiate world x/y/yaw."""
    def _load(self, root):
        super()._load(root)
        parents = {j.find("child").get("link"): j for j in root.findall("joint")}
        indices = {"base_link": 0}
        self.edges = []
        ancestors = [np.zeros(21, dtype=bool)]
        ancestors[0][:3] = True

        def include(name):
            if name in indices:
                return indices[name]
            j = parents[name]
            parent = include(j.find("parent").get("link"))
            xyz = _vector(j.find("origin"), "xyz")
            rx, ry, rz = _vector(j.find("origin"), "rpy")
            ori = _rotation(IDENTITY[2],rz) @ _rotation(IDENTITY[1],ry) @ _rotation(IDENTITY[0],rx)
            idx = None if j.get("type") == "fixed" else 3+NAMES.index(j.get("name"))
            mask = ancestors[parent].copy()
            axis = skew = square = None
            if idx is not None:
                mask[idx] = True
                axis = _vector(j.find("axis"), "xyz")
                axis /= np.linalg.norm(axis)
                skew = _skew(axis)
                square = skew @ skew
            self.edges.append((parent, xyz, ori, idx, axis, skew, square))
            indices[name] = len(ancestors)
            ancestors.append(mask)
            return indices[name]

        self.points_at = np.array([include(n) for n in NAMES_CP])
        self.mask = np.array(ancestors)[self.points_at]

    def geometry(self, q, *, z=0., jac=False):
        """World sphere centres, TCP rotations, and optionally point / TCP Jacobians."""
        p = np.empty((1+len(self.edges), 3))
        r = np.empty((len(p), 3, 3))
        p[0] = [q[0], q[1], z]
        r[0] = _rotation(IDENTITY[2], q[2])
        if jac:
            axes = np.zeros((21,3))
            origins = np.zeros((21,3))
            axes[2], origins[2] = IDENTITY[2], p[0]
        for j,(parent,xyz,ori,idx,axis,skew,square) in enumerate(self.edges,1):
            p[j] = p[parent] + r[parent] @ xyz
            rot = r[parent] @ ori
            if idx is not None:
                if jac:
                    axes[idx], origins[idx] = rot @ axis, p[j]
                rot = rot @ (IDENTITY + math.sin(q[idx])*skew + (1-math.cos(q[idx]))*square)
            r[j] = rot
        rots = r[self.points_at]
        pts = p[self.points_at] + (rots @ OFFSETS[:,:,None])[:,:,0]
        if not jac:
            return pts, rots[HANDS]
        angular = axes[None,:,:] * self.mask[:,:,None]
        linear = np.cross(angular, pts[:,None,:]-origins).transpose(0,2,1)
        linear[:,:,:2] = IDENTITY[:,:2]
        eef = np.concatenate((linear[HANDS], angular[HANDS].transpose(0,2,1)),axis=1).reshape(12,21)
        return pts, rots[HANDS], linear, eef


@dataclass(frozen=True)
class Boxes:
    lo: np.ndarray
    hi: np.ndarray
    shell: np.ndarray
    paths: np.ndarray | None = None

    def __len__(self):
        return len(self.lo)


def _bounds(link):
    lo, hi = link.aabb  # OG native world AABB; never substitute an object origin.
    lo, hi = _array(lo,3), _array(hi,3)
    if np.any(lo > hi):
        raise ValueError("invalid link AABB")
    return lo, hi


class LocalGeometry:
    """Episode-scoped catalogue. Fixed rigid geometry is sampled once; all moving
    rigid roots and articulated child links get a fresh world AABB each query.
    """
    def __init__(self, robot, objects):
        scene = robot.scene
        if not objects or objects.get("microwave") is None or objects.get("bag") is None:
            raise ValueError("Task40 avoidance requires this episode's native bag and microwave")
        self.microwave, self.bag = objects["microwave"], objects["bag"]
        bounds, shell, paths, self.moving = [], [], [], []
        for obj in scene.objects:
            if obj is robot or obj is self.bag or getattr(obj,"category",None) == "floors":
                continue
            links = getattr(obj, "links", None)
            if not links:
                continue  # no rigid links (e.g. non-rigid systems)
            for key, link in links.items():
                path = str(link.prim_path)
                if recorded_kind("external",path) != "external":
                    continue
                # Use the registered episode entity, never microwave_stand by prefix.
                if obj is self.microwave and key == "link_0":
                    continue
                if getattr(link, "visual_only", False) is True:
                    continue
                paths.append(path)
                shell.append(obj is self.microwave and key == "base_link")
                bounds.append(_bounds(link))
                if not (getattr(obj,"fixed_base",False) and
                        (link is getattr(obj,"root_link",None) or getattr(obj,"n_dof",None) == 0)):
                    self.moving.append((len(bounds)-1,link))
        if not any(shell):
            raise ValueError("registered microwave base_link geometry was not found")
        self.bounds = np.asarray(bounds,dtype=float).reshape(-1,2,3)
        self.shell = np.array(shell,dtype=bool)
        self.paths = np.array(paths,dtype=object)

    def nearby(self, base):
        for i,link in self.moving:
            self.bounds[i] = _bounds(link)
        lo, hi = self.bounds[:,0], self.bounds[:,1]
        d = np.maximum(np.maximum(lo-base, base-hi), 0.)
        keep = np.einsum("ij,ij->i",d,d) <= LOCAL**2
        return Boxes(lo[keep], hi[keep], self.shell[keep], self.paths[keep])

    def interaction(self, robot):
        """Relax only the matching hand near the actual toggle or holding the
        bag at an open microwave. Missing state never grants an exemption.
        """
        from omnigibson.object_states import Open, ToggledOn
        from omnigibson.controllers.controller_base import IsGraspingState
        state = self.microwave.states.get(ToggledOn)
        marker = getattr(state,"marker",None)
        if marker is None:
            marker = getattr(state,"visual_marker",None)
        try:
            button = None if marker is None else _array(marker.get_position_orientation()[0],3)
        except (AttributeError,TypeError,ValueError,RuntimeError):
            button = None  # missing optional interaction evidence: keep shell active
        opened = self.microwave.states.get(Open)
        placing = [False,False]
        try:
            if opened is not None and opened.get_value():
                for i,side in enumerate(SIDES):
                    placing[i] = robot.is_grasping(side,candidate_obj=self.bag) == IsGraspingState.TRUE
        except (AttributeError,KeyError,TypeError,ValueError,RuntimeError):
            pass  # unknown is not permission for the remaining hand(s)
        return placing, button


def distances(points, boxes, *, placing=(False,False), button=None):
    """All signed sphere-to-AABB clearances and outward world normals."""
    p, lo, hi = points[:,None,:], boxes.lo, boxes.hi
    delta = p - np.clip(p,lo,hi)
    length = np.linalg.norm(delta, axis=-1)
    normal = delta / np.maximum(length[:,:,None], 1e-15)
    i,j = np.nonzero(length == 0.)
    if len(i):
        faces = np.concatenate((points[i]-lo[j], hi[j]-points[i]),axis=1)
        f = np.argmin(faces,axis=1)
        length[i,j] = -faces[np.arange(len(i)),f]
        normal[i,j,f%3] = np.where(f<3,-1.,1.)
    h = length - RADII[:,None] - SAFE
    # Never exempt elbow, base, torso or camera. The solid shell AABB fills its
    # cavity, so allow the task hand through it only within the interaction zone.
    for k,hand in enumerate(HANDS):
        if placing[k] or (button is not None and np.linalg.norm(points[hand]-button)<.12):
            h[hand,boxes.shell & (length[hand] <= .14)] = np.inf
    return h, normal


def body_increment_map(yaw, d):
    """Derivative of R1Kinematics.integrate(q, d) wrt the three body increments."""
    u = .5*d[2]
    k = math.sin(u)/u if abs(u)>1e-5 else 1.-u*u/6
    dk = .5*(u*math.cos(u)-math.sin(u))/(u*u) if abs(u)>1e-5 else -u/6
    c,s = math.cos(yaw+u), math.sin(yaw+u)
    rot = np.array([[c,-s],[s,c]])
    m = np.eye(3)
    m[:2,:2] = k*rot
    m[:2,2] = rot @ (dk*d[:2]+.5*k*np.array([-d[1],d[0]]))
    return m


def solve(jac, normal_j, deficit, lo, hi, eef_weight=25.):
    """32 bounded FISTA iterations on the convex squared-hinge objective (SI)."""
    # Position is in metres; scale angular rows to a 20 cm lever arm.
    scales = np.tile([1.,1.,1.,.2,.2,.2],2)
    e = jac*scales[:,None]
    smooth = eef_weight*(e.T @ e) + 2e-5*np.eye(21)
    total = smooth + normal_j.T @ normal_j
    rate = 1./np.max(np.sum(abs(total),axis=1))
    x = y = np.zeros(21)
    for it in range(32):
        z = np.clip(y-rate*(smooth@y - np.maximum(deficit-normal_j@y,0.) @ normal_j),lo,hi)
        y = z+(it/(it+3.))*(z-x)
        x = z
    return x


class Avoidance:
    def __init__(self, model, *, dt=1/30, eef_weight=25.):
        self.model, self.eef_weight = model, eef_weight
        self.rated = np.r_[model.base_cap,model.velocity]*dt
        self.ticks = self.active = self.accepted = self.bounded = self.elapsed = self.count = 0
        self.peak = self.limit_peak = 0.
        self.links, self.pairs = Counter(), Counter()

    @classmethod
    def from_accessor(cls, accessor):
        import omnigibson as og
        dt = float(og.sim.get_sim_step_dt())
        if not math.isclose(dt,1/30,abs_tol=1e-7):
            raise ValueError("v1 requires the registered 30 Hz simulation")
        robot = accessor.robot
        result = cls(WholeBodyModel(),dt=dt)
        names = runtime_joint_names(robot)
        if not names or len(names) != 28 or not set(NAMES).issubset(names):
            raise ValueError("unverified R1Pro runtime DOF names")
        result.indices = [names.index(n) for n in NAMES]
        result.scene = LocalGeometry(robot,task40_scope_objects(accessor))
        return result

    def step(self, action, accessor):
        start = perf_counter_ns()
        robot = accessor.robot
        pos, quat = robot.get_position_orientation()
        pos = _array(pos,3)
        x,y,z,w = _array(quat,4)
        if abs(x*x+y*y+z*z+w*w-1.)>.002 or x*x+y*y>.001:
            raise ValueError("expected planar R1 odometry")
        yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        q = np.r_[pos[:2],yaw,_array(robot.get_joint_positions(),28)[self.indices]]
        boxes = self.scene.nearby(pos)
        task = self.scene.interaction(robot) if np.any(boxes.shell) else ((False,False),None)
        out = self.correct(action,q,boxes,z=pos[2],placing=task[0],button=task[1])
        self.elapsed += perf_counter_ns()-start
        return out

    def correct(self, action, q, boxes, *, z=0., placing=(False,False), button=None):
        a, q = _array(action,23), _array(q,21)
        self.ticks += 1
        self.count = max(self.count,len(boxes))
        if not len(boxes):
            return action
        m = self.model
        raw = np.r_[a[:3]*self.rated[:3], a[ACT]-q[3:]]
        cur,_ = m.geometry(q,z=z)
        nom = m.integrate(q,raw)
        pt,rot,jac,eef = m.geometry(nom,z=z,jac=True)
        args = dict(placing=placing,button=button)
        h0,_ = distances(cur,boxes,**args)
        h,n = distances(pt,boxes,**args)
        idx,obs = np.nonzero((np.minimum(h,h0)<ACTIVATE) & np.isfinite(h))
        if not len(idx):
            return action
        self.active += 1
        self.links.update(sorted({NAMES_CP[i] for i in idx}))
        if boxes.paths is not None:
            self.pairs.update(sorted({f"{NAMES_CP[i]} × {boxes.paths[j]}" for i,j in zip(idx,obs)}))
        low = np.r_[-self.rated[:3],np.maximum(-self.rated[3:],m.lower-q[3:])]
        high = np.r_[self.rated[:3],np.minimum(self.rated[3:],m.upper-q[3:])]
        if np.any(low>high):
            raise ValueError("no mechanically feasible one-tick action")
        anchor = np.clip(raw,low,high)
        if np.any(anchor != raw):
            self.bounded += 1
            self.limit_peak = max(self.limit_peak,float(np.max(np.abs((anchor-raw)/self.rated))))
            nom = m.integrate(q,anchor)
            pt,rot,jac,eef = m.geometry(nom,z=z,jac=True)
            h,n = distances(pt,boxes,**args)
            idx,obs = np.nonzero((np.minimum(h,h0)<ACTIVATE) & np.isfinite(h))
        # (1-alpha)*min(h_current,0) with alpha=0.45. Intersect the legal
        # box with the correction cap relative to the original VLA output.
        # If incompatible, only the explicit mechanical fallback may apply.
        shift = (raw-anchor)/self.rated
        lo = np.maximum((low-anchor)/self.rated,shift-CORRECTION_CAP)
        hi = np.minimum((high-anchor)/self.rated,shift+CORRECTION_CAP)
        req = .55*np.minimum(h0,0.)
        deficit = req[idx,obs] - h[idx,obs]
        d = anchor
        if np.any(deficit > 0) and np.all(lo<=hi):
            body = body_increment_map(q[2],anchor[:3])
            eef[:,:3] = eef[:,:3] @ body
            jac[:,:,:3] = jac[:,:,:3] @ body
            proj = np.einsum("ij,ijk->ik",n[idx,obs],jac[idx])*self.rated
            dx = solve(eef*self.rated, proj, deficit,lo,hi,self.eef_weight)
            if np.all(np.isfinite(dx)) and np.all(dx >= lo-1e-12) and np.all(dx <= hi+1e-12):
                candidate = np.clip(anchor + self.rated*dx,low,high)
                pts,rots = m.geometry(m.integrate(q,candidate),z=z)
                hc,_ = distances(pts,boxes,**args)
                old = np.maximum(req-h,0.)
                new = np.maximum(req-hc,0.)
                ee_cost = np.sum((pts[HANDS]-pt[HANDS])**2) + .02*np.sum((rots-rot)**2)
                if (np.isfinite(candidate).all() and hc.min() >= h.min()-1e-9
                        and not np.any((h>=0.) & (hc < -1e-9))
                        and np.sum(new**2)+self.eef_weight*ee_cost+2e-5*(dx@dx) < np.sum(old**2)-1e-12):
                    d = candidate
                    self.accepted += 1
                    self.peak = max(self.peak,float(np.max(np.abs((d-raw)/self.rated))))
        if np.array_equal(d,raw):
            return action
        result = a.copy()
        result[:3], result[ACT] = d[:3]/self.rated[:3], q[3:]+d[3:]
        if not np.isfinite(result).all():
            raise ValueError("non-finite corrected action")
        if hasattr(action,"new_tensor"):
            return action.new_tensor(result)
        return result.astype(action.dtype) if isinstance(action,np.ndarray) else result

    def receipt(self):
        return dict(wb_avoidance_mode="v1",total_ticks=self.ticks,intervened_ticks=self.active,
                    accepted_ticks=self.accepted,rate_limited_nominal_ticks=self.bounded,
                    mean_elapsed_ms=self.elapsed*1e-6/max(self.ticks,1),max_correction_rated=self.peak,
                    max_rate_limit_rated=self.limit_peak,
                    top_triggered_links=dict(self.links.most_common()),obstacle_count=self.count,
                    top_triggered_pairs=dict(self.pairs.most_common(10)))
