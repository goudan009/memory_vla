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
from . import task40_contact_spec as spec
from .spatial_truth import runtime_joint_names, task40_scope_objects

SAFE, ACTIVATE, LOCAL = .02, .06, 2.
REFRESH_RADIUS, REFRESH_TICKS = 3.2, 3  # broad phase, 10 Hz at the verified 30 Hz
OBS_WEIGHT, EEF_WEIGHT = 10., 1.
POSE_EPS, QUAT_DOT = .003, math.cos(math.radians(.5) / 2)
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


SELF_I, SELF_J = np.array(spec.self_sphere_pairs(NAMES_CP)).T
BASE_IDS = np.array([i for i,n in enumerate(NAMES_CP) if spec.support_planar_sphere(n)])
FLOOR_IDS = np.array([i for i,n in enumerate(NAMES_CP) if not spec.support_planar_sphere(n)])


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
    door: np.ndarray | None = None
    bag: np.ndarray | None = None
    low_overlay: np.ndarray | None = None

    def __len__(self):
        return len(self.lo)


def _bounds(link):
    lo, hi = link.aabb  # OG native world AABB; never substitute an object origin.
    lo, hi = _array(lo,3), _array(hi,3)
    if np.any(lo > hi):
        raise ValueError("invalid link AABB")
    return lo, hi


def _pose(link):
    pos, quat = link.get_position_orientation()
    pos, quat = _array(pos, 3), _array(quat, 4)
    norm = float(quat @ quat)
    if abs(norm - 1.) > .002:
        raise ValueError("invalid link pose quaternion")
    return pos.copy(), quat / math.sqrt(norm)


def _rotations(q):
    """xyzw -> (..., 3, 3), including an empty batch."""
    x, y, z, w = q.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(-1,3,3)


class LocalGeometry:
    """Episode-scoped world boxes; never poll distant PhysX links on the hot path.
    The halo follows the robot against cached boxes. This is a local, slow-motion
    approximation, not detection of arbitrary teleports from outside the halo.
    """
    def __init__(self, robot, objects):
        scene = robot.scene
        if not objects or objects.get("microwave") is None or objects.get("bag") is None:
            raise ValueError("Task40 avoidance requires this episode's native bag and microwave")
        self.microwave, self.bag = objects["microwave"], objects["bag"]
        bounds, shell, door, bag, overlay, paths, moving = [], [], [], [], [], [], []
        for obj in scene.objects:
            if obj is robot or getattr(obj,"category",None) in spec.GROUND_CATEGORIES:
                continue
            links = getattr(obj, "links", None)
            if not links:
                continue  # no rigid links (e.g. non-rigid systems)
            for key, link in links.items():
                path = str(link.prim_path)
                if (spec.ground_path(path) or spec.self_path(path)
                        or any(part.startswith("meta__") for part in
                               (str(key), str(getattr(link, "name", "")), *path.split("/")))):
                    continue
                # Use the registered episode entity, never microwave_stand by prefix.
                if getattr(link, "visual_only", False) is True:
                    continue
                lo, hi = _bounds(link)
                # Unknown floor coverings: low world top AND slab geometry.
                # Do not discard small upright obstacles merely for being low.
                region = spec.task_region(obj is self.bag, obj is self.microwave, key)
                overlay.append(region is None and not spec.known_external(path) and spec.ground_overlay(lo,hi))
                paths.append(path)
                shell.append(region == "shell")
                door.append(region == "door")
                bag.append(region == "bag")
                bounds.append((lo, hi))
                if not (getattr(obj,"fixed_base",False) and
                        (link is getattr(obj,"root_link",None) or getattr(obj,"n_dof",None) == 0)):
                    moving.append((len(bounds)-1,link))
        if not any(shell):
            raise ValueError("registered microwave base_link geometry was not found")
        self.bounds = np.asarray(bounds,dtype=float).reshape(-1,2,3)
        self.shell = np.array(shell,dtype=bool)
        self.paths = np.array(paths,dtype=object)
        self.door_mask = np.array(door,dtype=bool)
        self.bag_mask = np.array(bag,dtype=bool)
        self.low_overlay = np.array(overlay,dtype=bool)
        self.moving_ids = np.array([i for i,_ in moving], dtype=int)
        self.moving_links = [link for _,link in moving]
        # Registration just sampled all bounds. Re-entry, unlike the first
        # tick, needs an immediate refresh even if fewer than 3 ticks elapsed.
        # Treat the *initial world box* as an oriented box rigidly attached
        # to the link. Its basis in link coordinates is R0.T, not identity:
        # re-boxing eight local corners first would inflate a rotated door twice.
        poses = [_pose(link) for link in self.moving_links]
        self.last_pos = np.asarray([p for p,_ in poses]).reshape(-1,3)
        self.last_quat = np.asarray([q for _,q in poses]).reshape(-1,4)
        self.box_basis = _rotations(self.last_quat).transpose(0,2,1)
        initial = self.bounds[self.moving_ids]
        self.local_center = np.einsum("nij,nj->ni", self.box_basis, initial.mean(axis=1)-self.last_pos)
        self.half0 = (initial[:,1]-initial[:,0]) * .5
        self.interaction_at = -1
        self.interaction_value = None
        self.refresh_at = np.full(len(moving), REFRESH_TICKS, dtype=int)
        self.tick = 0

    def nearby(self, base):
        lo, hi = self.bounds[:,0], self.bounds[:,1]
        d = np.maximum(np.maximum(lo-base, base-hi), 0.)
        dist2 = np.einsum("ij,ij->i",d,d)
        near = dist2[self.moving_ids] <= REFRESH_RADIUS**2
        self.refresh_at[~near] = self.tick
        due = np.flatnonzero(near & (self.refresh_at <= self.tick))
        if due.size:
            ids = self.moving_ids[due]
            poses = [_pose(self.moving_links[k]) for k in due]
            pos = np.asarray([v[0] for v in poses])
            quat = np.asarray([v[1] for v in poses])
            dp = pos - self.last_pos[due]
            changed = ((np.einsum("ij,ij->i", dp, dp) >= POSE_EPS**2) |
                       (abs(np.einsum("ij,ij->i", quat, self.last_quat[due])) <= QUAT_DOT))
            if changed.any():
                slots, live = due[changed], ids[changed]
                rotation = _rotations(quat[changed])
                center = pos[changed] + np.einsum("nij,nj->ni", rotation, self.local_center[slots])
                basis = rotation @ self.box_basis[slots]
                half = np.einsum("nij,nj->ni", abs(basis), self.half0[slots])
                self.bounds[live,0], self.bounds[live,1] = center-half, center+half
                self.last_pos[slots], self.last_quat[slots] = pos[changed], quat[changed]
            d = np.maximum(np.maximum(lo[ids]-base, base-hi[ids]), 0.)
            dist2[ids] = np.einsum("ij,ij->i",d,d)
            self.refresh_at[due] = np.where(dist2[ids] <= REFRESH_RADIUS**2,
                                            self.tick + REFRESH_TICKS, self.tick)
        self.tick += 1
        keep = dist2 <= LOCAL**2
        return Boxes(lo[keep], hi[keep], self.shell[keep], self.paths[keep], self.door_mask[keep], self.bag_mask[keep], self.low_overlay[keep])

    def interaction(self, robot):
        """Throttle the marker read, not the hand-zone decision: current native EEF
        positions are needed on each shell tick. Missing geometry fails closed.
        """
        if self.tick >= self.interaction_at:
            try:
                from omnigibson.object_states import ToggledOn
                state = self.microwave.states.get(ToggledOn)
                marker = getattr(state,"marker",None)
                if marker is None:
                    marker = getattr(state,"visual_marker",None)
                self.interaction_value = _array(marker.get_position_orientation()[0],3)
            except (ImportError, AttributeError,KeyError,TypeError,ValueError,RuntimeError):
                self.interaction_value = None
            self.interaction_at = self.tick + REFRESH_TICKS
        allowed = []
        for side in SIDES:
            try:
                pos = None if self.interaction_value is None else _array(robot.get_eef_pose(side)[0],3)
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                pos = None
            allowed.append(spec.in_button_zone(pos,self.interaction_value))
        return allowed


def distances(points, boxes, *, button_hands=(False,False), stage=None):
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
    if boxes.low_overlay is not None:
        h[np.ix_(BASE_IDS,boxes.low_overlay)] = np.inf
    # Same immutable permissions for nominal and candidate: a predicted motion
    # cannot earn a button exemption. Never unmask the entire oven shell.
    for k,hand in enumerate(HANDS):
        allowed = spec.hand_permissions(stage,button_hands[k])
        if allowed["shell"]:
            h[hand,boxes.shell] = np.inf
        if allowed["bag"] and boxes.bag is not None:
            h[hand,boxes.bag] = np.inf
        if allowed["door"] and boxes.door is not None:
            h[hand,boxes.door] = np.inf
    return h, normal


def self_clearances(points):
    """Signed sphere-pair margin and normals expressed in the same world frame."""
    delta = points[SELF_I] - points[SELF_J]
    norms = np.linalg.norm(delta,axis=1)
    return norms-RADII[SELF_I]-RADII[SELF_J]-spec.SAFE_SELF, delta/np.maximum(norms[:,None],1e-15)


def constraint_set(points, boxes, args):
    ext,norm = distances(points,boxes,**args)
    self_h,self_n = self_clearances(points)
    floor = points[FLOOR_IDS,2] - RADII[FLOOR_IDS] - SAFE - spec.FLOOR_Z
    return np.concatenate((ext.ravel(), self_h, floor)), norm, self_n


def constraint_rows(active, boxes, jac, normals, self_normals):
    """Analytic gradient of each selected physical clearance, in flattened layout."""
    ext_end = len(NAMES_CP)*len(boxes)
    self_end = ext_end+len(SELF_I)
    ext = active[active<ext_end]
    pairs = active[(active>=ext_end)&(active<self_end)]-ext_end
    floor = FLOOR_IDS[active[active>=self_end]-self_end]
    rows = []
    if ext.size:
        i,j = np.divmod(ext,len(boxes))
        rows.append(np.einsum("ij,ijk->ik",normals[i,j],jac[i]))
    if pairs.size:
        rows.append(np.einsum("ij,ijk->ik",self_normals[pairs],jac[SELF_I[pairs]]-jac[SELF_J[pairs]]))
    if floor.size:
        rows.append(jac[floor,2])
    return np.concatenate(rows,axis=0) if rows else np.empty((0,21))


def constraint_labels(active,boxes):
    links, pairs = set(),set()
    ext_end = len(NAMES_CP)*len(boxes)
    for k in active:
        if k < ext_end:
            i,j = divmod(int(k),len(boxes))
            links.add(NAMES_CP[i])
            if boxes.paths is not None:
                pairs.add(f"{NAMES_CP[i]} × {boxes.paths[j]}")
        elif k-ext_end < len(SELF_I):
            i,j = SELF_I[k-ext_end],SELF_J[k-ext_end]
            links.update((NAMES_CP[i],NAMES_CP[j]))
            pairs.add(f"self:{NAMES_CP[i]} × {NAMES_CP[j]}")
        else:
            link = NAMES_CP[FLOOR_IDS[k-ext_end-len(SELF_I)]]
            links.add(link)
            pairs.add(f"{link} × ground:plane")
    return sorted(links),sorted(pairs)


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


def solve(jac, normal_j, deficit, lo, hi, eef_weight=EEF_WEIGHT):
    """Diagonal metric, box-projected accelerated squared-hinge minimization.

    Normalizing the diagonal of the upper curvature bound avoids slow progress
    along redundant joints. Non-BLAS einsum contractions keep these tiny
    reductions serial, without changing process-wide settings shared with VLA.
    """
    e = jac * np.tile([1.,1.,1.,.2,.2,.2],2)[:,None]
    smooth = eef_weight*np.einsum("ki,kj->ij", e,e) + 2e-5*np.eye(21)
    total = smooth + OBS_WEIGHT*np.einsum("ki,kj->ij", normal_j,normal_j)
    scale = 1 / np.sqrt(total.diagonal())
    rate = 1 / np.max(np.sum(abs(total)*scale[:,None]*scale, axis=1))
    factors = rate * scale**2
    x = y = np.zeros(21)
    for it in range(48):
        violation = np.maximum(deficit-np.einsum("ij,j->i", normal_j,y),0.)
        grad = np.einsum("ij,j->i", smooth,y) - OBS_WEIGHT*np.einsum("i,ij->j", violation,normal_j)
        z = np.clip(y-factors*grad,lo,hi)
        y = z+(it/(it+3.))*(z-x)
        x = z
    return x


class Avoidance:
    def __init__(self, model, *, dt=1/30, eef_weight=EEF_WEIGHT):
        self.model, self.eef_weight = model, eef_weight
        self.rated = np.r_[model.base_cap,model.velocity]*dt
        self.ticks = self.active = self.accepted = self.bounded = self.elapsed = self.count = 0
        self.geometry_ns = self.solver_ns = 0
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

    def step(self, action, accessor, *, stage=None):
        start = perf_counter_ns()
        robot = accessor.robot
        pos, quat = robot.get_position_orientation()
        pos = _array(pos,3)
        x,y,z,w = _array(quat,4)
        if abs(x*x+y*y+z*z+w*w-1.)>.002 or x*x+y*y>.001:
            raise ValueError("expected planar R1 odometry")
        yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        q = np.r_[pos[:2],yaw,_array(robot.get_joint_positions(),28)[self.indices]]
        query_start = perf_counter_ns()
        boxes = self.scene.nearby(pos)
        allowed = self.scene.interaction(robot) if np.any(boxes.shell) else (False,False)
        solve_start = perf_counter_ns()
        out = self.correct(action,q,boxes,z=pos[2],button_hands=allowed,stage=stage)
        end = perf_counter_ns()
        self.geometry_ns += solve_start - query_start  # local AABBs and interaction data
        self.solver_ns += end - solve_start  # entire CPU correction: FK, solve, acceptance
        self.elapsed += end - start
        return out

    def correct(self, action, q, boxes, *, z=0., button_hands=(False,False), stage=None):
        a, q = _array(action,23), _array(q,21)
        self.ticks += 1
        self.count = max(self.count,len(boxes))
        m = self.model
        raw = np.r_[a[:3]*self.rated[:3], a[ACT]-q[3:]]
        cur,_ = m.geometry(q,z=z)
        nom = m.integrate(q,raw)
        pt,rot,jac,eef = m.geometry(nom,z=z,jac=True)
        args = dict(button_hands=button_hands,stage=stage)
        h0,_,_ = constraint_set(cur,boxes,args)
        h,n,self_n = constraint_set(pt,boxes,args)
        active = np.flatnonzero((np.minimum(h,h0)<ACTIVATE) & np.isfinite(h))
        if not len(active):
            return action
        self.active += 1
        links,pairs = constraint_labels(active,boxes)
        self.links.update(links)
        self.pairs.update(pairs)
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
            h,n,self_n = constraint_set(pt,boxes,args)
            active = np.flatnonzero((np.minimum(h,h0)<ACTIVATE) & np.isfinite(h))
        # (1-alpha)*min(h_current,0) with alpha=0.45. Intersect the legal
        # box with the correction cap relative to the original VLA output.
        # If incompatible, only the explicit mechanical fallback may apply.
        shift = (raw-anchor)/self.rated
        lo = np.maximum((low-anchor)/self.rated,shift-CORRECTION_CAP)
        hi = np.minimum((high-anchor)/self.rated,shift+CORRECTION_CAP)
        req = .55*np.minimum(h0,0.)
        deficit = req[active] - h[active]
        d = anchor
        if np.any(deficit > 0) and np.all(lo<=hi):
            body = body_increment_map(q[2],anchor[:3])
            eef[:,:3] = eef[:,:3] @ body
            jac[:,:,:3] = jac[:,:,:3] @ body
            proj = constraint_rows(active,boxes,jac,n,self_n)*self.rated
            dx = solve(eef*self.rated, proj, deficit,lo,hi,self.eef_weight)
            if np.all(np.isfinite(dx)) and np.all(dx >= lo-1e-12) and np.all(dx <= hi+1e-12):
                candidate = np.clip(anchor + self.rated*dx,low,high)
                pts,rots = m.geometry(m.integrate(q,candidate),z=z)
                hc,_,_ = constraint_set(pts,boxes,args)
                old = np.maximum(req-h,0.)
                new = np.maximum(req-hc,0.)
                ee_cost = np.sum((pts[HANDS]-pt[HANDS])**2) + .02*np.sum((rots-rot)**2)
                if (np.isfinite(candidate).all() and hc.min() >= h.min()-1e-9
                        and not np.any((h>=0.) & (hc < -1e-9))
                        and OBS_WEIGHT*np.sum(new**2)+self.eef_weight*ee_cost+2e-5*(dx@dx)
                            < OBS_WEIGHT*np.sum(old**2)-1e-12):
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
        return dict(contact_spec_version=spec.SPEC_VERSION,wb_avoidance_mode="v1",total_ticks=self.ticks,intervened_ticks=self.active,
                    accepted_ticks=self.accepted,rate_limited_nominal_ticks=self.bounded,
                    mean_elapsed_ms=self.elapsed*1e-6/max(self.ticks,1),max_correction_rated=self.peak,
                    geometry_query_ms=self.geometry_ns*1e-6/max(self.ticks,1),
                    solver_ms=self.solver_ns*1e-6/max(self.ticks,1),
                    max_rate_limit_rated=self.limit_peak,
                    top_triggered_links=dict(self.links.most_common()),obstacle_count=self.count,
                    top_triggered_pairs=dict(self.pairs.most_common(10)))
