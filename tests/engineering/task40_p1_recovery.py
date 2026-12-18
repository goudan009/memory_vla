"""P1 screening on held-out demonstrations. No policy, physics or P3 approval.

Use measured joint states and integrate the observed body twist in the anchor
frame. Track identical bimanual poses after rate-limited entry into distinct
redundant postures. Predict difficulty by an 8-step linearized QP. Separately
roll out bounded differential IK with full nonlinear FK as a kinematic check.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog, lsq_linear, minimize
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
K, D, DT = 8, 4, 1/30
SCALE = np.tile([.005]*3 + [np.deg2rad(2)]*3, 2)
DOOR = 'task040_8f4e844fcf43'
GRASP = 'task040_1967bff4ce71'
# All tolerances, including the recovery envelope, are exploratory.
ENVELOPE = np.linspace(4., 1., K)
I = np.eye(21)


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def drive(a):
    return np.sinc(a/(2*np.pi))*rot(a/2)


def advance(q, u):
    """Exact SE(2) body twist over DT. Joint coordinates use rates only here."""
    p = q + DT*u
    p[:2] = q[:2] + DT*rot(q[2])@drive(DT*u[2])@u[:2]
    return p


def rates(q, p):
    u = (p-q)/DT
    u[:2] = np.linalg.solve(rot(q[2])@drive(DT*u[2]), u[:2])
    return u


def rotvec(a, b):
    return Rotation.from_matrix(a@b.T).as_rotvec()


def error(f, ref):
    # Fixed-frame rotation residual. Its norm equals the body residual norm.
    return np.concatenate([np.r_[p-t, rotvec(R,T)] for (p,R),(t,T) in zip(f,ref)])


def pose_error(e):
    e = np.reshape(e, (-1, 2, 6))
    return np.linalg.norm(e[..., :3], axis=-1).max(), np.linalg.norm(e[..., 3:], axis=-1).max()


class Robot:
    def __init__(self, chains):
        self.chains = []
        self.lo = np.full(21, -np.inf)
        self.hi = -self.lo
        self.cap = np.r_[.75, .75, 1., np.zeros(18)]
        for chain in chains:
            rows = []
            for origin, axis, i, lo, hi, cap in chain:
                if i is None:
                    rows.append((origin, None, None))
                    continue
                i += 3
                self.lo[i], self.hi[i], self.cap[i] = lo, hi, cap
                rows.append((origin, axis, i))
            self.chains.append(rows)
        if np.min(self.cap) <= 0:
            raise ValueError('Incomplete limits')

    def fk(self, q):
        J = np.zeros((12, 21))
        x = []
        RB = np.eye(3)
        RB[:2,:2] = rot(q[2])
        for side, chain in enumerate(self.chains):
            p, R, joints = np.r_[q[:2], 0.], RB, []
            for origin, axis, i in chain:
                p = p+R@origin[:3,3]
                R = R@origin[:3,:3]
                if i is not None:
                    joints.append((i, p, R@axis))
                    R = R@Rotation.from_rotvec(axis*q[i]).as_matrix()
            p = p - .06*R[:,2]
            x.append((p, R))
            j = J[6*side:6*side+6]
            # Geometric Jacobian in fixed frame, body velocity columns.
            j[:3,:2] = RB[:,:2]
            j[:,2] = [q[1]-p[1], p[0]-q[0], 0., 0., 0., 1.]
            ids, pivots, axes = zip(*joints)
            j[:3,ids] = np.cross(axes, p-pivots).T
            j[3:,ids] = np.array(axes).T
        return x, J

    def valid(self, q):
        return bool(np.isfinite(q).all() and (q >= self.lo-1e-9).all() and
                    (q <= self.hi+1e-9).all())

    def check(self, q):
        x, J = self.fk(q)
        fd = np.column_stack([error(self.fk(advance(q,u*3e-5))[0],
                                    self.fk(advance(q,-u*3e-5))[0])/2e-6 for u in I])
        mismatch = float(abs(J-fd).max())
        if mismatch > 1e-6:
            raise ValueError('Jacobian failed finite differences')
        return mismatch

    def bounds(self, q, h=1):
        return (np.maximum(-self.cap, (self.lo-q)/(h*DT)),
                np.minimum(self.cap, (self.hi-q)/(h*DT)))

    def step(self, q, u):
        p = advance(q, u)
        if not self.valid(p) or np.max(abs(u)/self.cap) > 1+1e-8:
            raise ValueError('Rate or position limit')
        return p


def alternative(r, ref, Q):
    """Project slowly varying offsets into the pose-preserving manifold.

    Preparation starts from the same q and moves at bounded speeds while
    preserving both hands. No teleporting the initial configuration.
    """
    for shift in (.10, -.10, .05, -.05, .025, -.025):
        prev = Q[0]
        seq = []
        entry = []
        for i in range(-11, len(Q)):
            k = max(0,i)
            z = Q[k].copy()
            z[0] += shift*min(1., (12+i)/12)
            # Keep base biased, allow both arms and torso to accommodate.
            weights = np.r_[.055,.085,.08,np.ones(18)]
            for _ in range(12):
                f, j = r.fk(z)
                e = error(f,ref[k])
                if np.max(abs(e)) < 1e-6:
                    break
                A = j*weights
                w = -A.T@np.linalg.solve(A@A.T+1e-7*np.eye(12),e)
                if (z+w*weights < r.lo).any() or (z+w*weights > r.hi).any():
                    fit = lsq_linear(np.vstack([A,3e-4*I]),np.r_[-e,np.zeros(21)],
                        bounds=((r.lo-z)/weights,(r.hi-z)/weights),method='bvls')
                    if not fit.success:
                        break
                    w = fit.x
                step = w*weights
                step[:2] = rot(z[2])@step[:2]
                z = np.clip(z+step,r.lo,r.hi)
            pe, ae = pose_error(error(r.fk(z)[0],ref[k]))
            if (pe > .0001 or ae > .0005 or not r.valid(z)
                    or np.max(abs(rates(prev,z))/r.cap) > 1+1e-8):
                break
            if i <= 0:
                entry.append(z)
            if i >= 0:
                seq.append(z)
            prev = z
        if len(seq)==len(Q) and abs(seq[0][0]-Q[0][0]) >= .018:
            return np.array(seq), entry
    return None


def lp_demand(r,q,ref):
    # V0.4 directional LP at recovery onset, averaged over upcoming speeds.
    j = r.fk(q)[1][[0,1,2,6,7,8]]
    lo, hi = r.bounds(q,K)
    A = np.vstack((np.c_[I,-hi],np.c_[-I,lo]))
    vals = []
    for f,g in zip(ref[:-1],ref[1:]):
        v = np.concatenate([b[0]-a[0] for a,b in zip(f,g)])/DT
        ans = linprog(np.r_[np.zeros(21),1.], A_ub=A,b_ub=np.zeros(42),
                      A_eq=np.c_[j,np.zeros(6)],b_eq=v,
                      bounds=[(None,None)]*21+[(0,None)], method='highs')
        if not ans.success or np.max(abs(j@ans.x[:-1]-v))>1e-6:
            raise RuntimeError('velocity LP infeasible or inaccurate')
        vals.append(float(ans.fun))
    return np.mean(vals)


def predict(r,Q,U,ref,z):
    """Condensed linear QP in normalized action deviations plus one slack.

    Positive-definite cost. Try the unconstrained minimizer first, then solve
    the nonnegative dual. Certify the primal inequalities and duality gap.
    """
    n = K*21+1
    L = np.zeros((21,n))
    bias = z-Q[0]
    H = np.eye(n)*(.02/K)
    H[-1,-1] = 1.
    g = np.zeros(n)
    A, b, terms = [], [], []
    for i,(q,p,u) in enumerate(zip(Q,Q[1:],U)):
        B = I*DT
        B[:2,:2] = DT*rot(q[2])@drive(DT*u[2])
        B[:2,2] = ((advance(q,u+1e-5*I[2])-advance(q,u-1e-5*I[2]))/2e-5)[:2]
        F = I.copy()
        F[:2,2] = [q[1]-p[1],p[0]-q[0]]
        bias = F@bias
        L = F@L
        L[:,21*i:21*i+21] += B*r.cap
        f,J = r.fk(p)
        J[:,:2] = J[:,:2]@rot(-p[2])
        E = (J@L)/SCALE[:,None]
        e = (error(f,ref[i+1])+J@bias)/SCALE
        terms.append((e,E))
        H += E.T@E/K
        g += E.T@e/K
        for sign in [-1.,1.]:
            G = sign*E
            G[:,-1] = -1
            A.append(G)
            b.append(ENVELOPE[i]-sign*e)
        A.extend([L[3:],-L[3:]])
        b.extend([(r.hi-p-bias)[3:],(p+bias-r.lo)[3:]])
    A.extend([np.eye(n)[:-1], -np.eye(n)])
    b.extend([1.-(U/r.cap).ravel(),np.r_[1.+(U/r.cap).ravel(),0.]])
    A,b = np.vstack(A),np.concatenate(b)
    # Scale rows in H metric for the dual.
    chol = cho_factor(H)
    y0 = -cho_solve(chol,g)
    M = cho_solve(chol,A.T)
    scale = np.sqrt(np.maximum(np.sum(M.T*A,axis=1),1e-20))
    A /= scale[:,None]
    b /= scale
    M /= scale
    y, gap = y0,0.
    if np.max(A@y-b)>1e-8:
        c = b-A@y0
        def objective(m):
            a = A@(M@m)
            return float(m@(.5*a+c)),a+c
        ans = minimize(objective,np.zeros(len(b)),jac=True,method='L-BFGS-B',
                       bounds=[(0.,None)]*len(b),
                       options={'maxiter':1200,'ftol':1e-14,'gtol':1e-9})
        y = y0-M@ans.x
        gap = abs(ans.x@(A@y-b))
        if np.max((A@y-b)*scale) > 1e-5 or gap>1e-4:
            return None
    s = max(0.,y[-1])
    track = np.mean([np.sum((e+E@y)**2) for e,E in terms])
    effort = .02*np.sum(y[:-1]**2)/K
    q = z.copy()
    worst = 0.
    for i,u in enumerate(U+y[:-1].reshape(K,21)*r.cap):
        q = advance(q,u)
        if not r.valid(q) or np.max(abs(u)/r.cap)>1+1e-6:
            return None
        worst = max(worst,np.max(abs(error(r.fk(q)[0],ref[i+1])/SCALE))-ENVELOPE[i]-s)
    return dict(cost=s*s+track+effort, slack=s, tracking=track, effort=effort,
                nonlinear_excess=worst, gap=gap)


def track(r,Q,U,ref,z,mode):
    """Independent, bounded, one-step receding IK. Never uses the QP answer."""
    residual = []
    q = z.copy()
    for i,u in enumerate(U):
        f,J = r.fk(q)
        lo,hi = r.bounds(q)
        A = J*(DT*r.cap)/SCALE[:,None]
        b = -error(f,ref[i+1])/SCALE
        keep = np.arange(3 if mode=='base_nominal' else 0,21)
        # In base_nominal, nominal base movements still occur while
        # corrective authority is restricted to torso and arms.
        y = u/r.cap
        C = np.vstack([A[:,keep],.05*I[keep][:,keep]])
        d = np.r_[b-A@y,np.zeros(len(keep))]
        delta = lsq_linear(C,d,bounds=((lo/r.cap-y)[keep],(hi/r.cap-y)[keep]),
                           method='bvls',tol=1e-9)
        if not delta.success:
            raise RuntimeError('bounded controller failed')
        y[keep] += delta.x
        q = r.step(q, y*r.cap)
        residual.append(error(r.fk(q)[0],ref[i+1]))
    e = np.abs(residual)/SCALE
    norm = e.max(axis=1)
    pe,ae = pose_error(residual[-1])
    hold = next((i+1 for i in range(K) if np.max(norm[i:])<=1),None)
    return dict(terminal_mm=1000*pe,terminal_deg=np.rad2deg(ae),
                terminal=norm[-1],mean_sq=float(np.mean(e**2)),settled_tick=hold,
                recovered=bool(np.all(norm<=ENVELOPE+1e-8)))


def evaluate(r,Q,ref):
    U = np.array([rates(a,b) for a,b in zip(Q,Q[1:])])
    maxp,maxa = pose_error([error(r.fk(q)[0],f) for q,f in zip(Q,ref)])
    row = dict(start=Q[0].tolist(),match_mm=maxp*1000, match_deg=np.rad2deg(maxa),
               rate_fraction=np.max(abs(U)/r.cap),
               min_joint_margin_rad=np.minimum(Q[D]-r.lo,r.hi-Q[D]).min(),
               demand=lp_demand(r,Q[D],ref[D:]), trials={})
    for case in ('normal','all_hold','right_hold'):
        z = Q[0].copy()
        for u in U[:D].copy():
            if case=='all_hold':
                u[:] = 0
            if case=='right_hold':
                u[14:] = 0
            z = r.step(z,u)
        init = error(r.fk(z)[0],ref[D])
        p,a = pose_error(init)
        row['trials'][case] = dict(initial_mm=1000*p,initial_deg=np.rad2deg(a),
             qp=predict(r,Q[D:],U[D:],ref[D:],z),
             **{mode:track(r,Q[D:],U[D:],ref[D:],z,mode)
                for mode in ('whole','base_nominal')})
    return row


def select(r,rows):
    # Order windows by right TCP travel during injection, never by recovery.
    windows = []
    for start in range(0,len(rows)-D-K,4):
        data = rows[start:start+D+K+1]
        Q = np.c_[np.zeros((len(data),3)),data[:,3:]]
        if (Q < r.lo-.001).any() or (Q > r.hi+.001).any():
            continue
        # Numerical boundary repair only, with magnitude recorded per window.
        repaired = np.clip(Q,r.lo,r.hi)
        clip = float(abs(Q-repaired).max())
        Q = repaired
        U = np.c_[data[:-1,:3], np.diff(Q[:,3:],axis=0)/DT]
        if np.max(abs(U)/r.cap)>1.+1e-9:
            continue
        for i,u in enumerate(U):
            Q[i+1,:3] = advance(Q[i],u)[:3]
        dist = np.linalg.norm(r.fk(Q[D])[0][1][0]-r.fk(Q[0])[0][1][0])
        if dist >= .005:
            windows.append((dist,start,Q,clip))
    for dist,start,Q,clip in sorted(windows,key=lambda x:-x[0])[:5]:
        ref = [r.fk(q)[0] for q in Q]
        alt = alternative(r,ref,Q)
        if alt is None:
            continue
        seq,entry = alt
        x,y = evaluate(r,Q,ref),evaluate(r,seq,ref)
        return dict(offset=start, displacement_mm=dist*1000,clipped_rad=clip,
                    entry_ticks=len(entry),base_shift_m=seq[0,0]-Q[0,0],pair=[x,y])
    return None


def summary(rows):
    out = {}
    for case in ('normal','all_hold','right_hold'):
        for mode in ('whole','base_nominal'):
            tested = [w for w in rows if all(m['trials']['normal'][mode]['recovered'] for m in w['pair'])]
            pairs = [[m['trials'][case] for m in w['pair']] for w in tested]
            results = [t[mode] for pair in pairs for t in pair]
            metric = dict(pairs=len(pairs),recovered=sum(z['recovered'] for z in results),
                discordant_pairs=sum(a[mode]['recovered']!=b[mode]['recovered'] for a,b in pairs),
                median_terminal_mm=float(np.median([z['terminal_mm'] for z in results])) if results else None,
                median_abs_paired_rmse_delta=float(np.median([abs(np.sqrt(a[mode]['mean_sq'])-
                     np.sqrt(b[mode]['mean_sq'])) for a,b in pairs])) if pairs else None)
            if mode=='whole' and case!='normal':
                good = [w for w in tested if all(m['trials'][case]['qp'] is not None for m in w['pair'])]
                metric['qp_uncertified_pairs'] = len(tested)-len(good)
                for pred in ('demand','cost'):
                    diffs = []
                    for w in good:
                        z = [(m['demand'] if pred=='demand' else m['trials'][case]['qp']['cost'],
                              m['trials'][case][mode]['mean_sq']) for m in w['pair']]
                        diffs.append(np.subtract(*z))
                    if diffs:
                        a,b = np.array(diffs).T
                        metric[pred+'_paired_spearman'] = float(spearmanr(a,b)[0]) if len(a)>=3 and np.ptp(a)>0 and np.ptp(b)>0 else None
                        metric[pred+'_concordant'] = int((a*b>0).sum())
            out[case+'_'+mode] = metric
    return out


def main():
    import pyarrow.parquet as pq
    from task40_stage_motion_space import (StageRegistry, URDF_SHA, chain,
                                             INDICES, GROUPS, sha)
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['validation'],default='validation')
    args = parser.parse_args()
    root = Path(os.environ['MEMORY_VLA_INPUT_DIR'])
    data = (root/args.split).resolve(strict=True)
    manifest = root/'data_manifest.json'
    info = json.loads(manifest.read_text())['views'][args.split]
    reg = StageRegistry.load(root/'stage_registry.json')
    urdf = root/'r1pro.urdf'
    if reg.task_id!=40 or info['tasks']!=[40] or sha(urdf)!=URDF_SHA:
        raise ValueError('Task or URDF mismatch')
    def file(rel):
        p = (data/rel).resolve(strict=True)
        if not p.is_relative_to(data) or sha(p)!=info['files'][rel]:
            raise ValueError('Source hash mismatch')
        return p
    modality = json.loads(file('meta/modality.json').read_text())['state']
    for name,(lo,hi) in GROUPS.items():
        if modality[name]!={'start':lo,'end':hi}:
            raise ValueError('State mapping')
    xml = ElementTree.parse(urdf).getroot()
    r = Robot([chain(xml,s) for s in ('left','right')])
    records, rejected, seen, count = [], [], set(), 0
    fd = None
    for rel in sorted(info['files']):
        if not rel.startswith('data/') or not rel.endswith('.parquet'):
            continue
        t = pq.read_table(file(rel),columns=['episode_index','frame_index','observation.state'])
        eid, ticks = np.asarray(t['episode_index']), np.asarray(t['frame_index'])
        raw = np.array(t['observation.state'].to_pylist(),dtype=float)
        if raw.shape!=(len(eid),61) or not np.isfinite(raw).all():
            raise ValueError('Invalid state')
        for e in np.unique(eid):
            e = int(e)
            mask = eid==e
            x = raw[mask][:,[0,1,2,*INDICES]]
            if e in seen or len(x)!=reg.lengths[e] or not np.array_equal(ticks[mask],np.arange(len(x))):
                raise ValueError('Frame identity')
            seen.add(e)
            count += len(x)
            if fd is None:
                fd = r.check(np.r_[0.,0.,.2,x[0,3:]])
            for o in reg.episodes[e]:
                if o.stage_id not in (DOOR,GRASP):
                    continue
                w = select(r,x[o.start:o.end])
                if w is None:
                    rejected.append([e,o.stage_id,int(o.start)])
                    continue
                w.update(episode=e, stage=o.stage_id, frame=int(o.start+w.pop('offset')))
                records.append(w)
            print('P1 episodes',len(seen),'pairs',len(records),flush=True)
    if seen!=set(info['episodes']) or count!=info['rows']:
        raise ValueError('Coverage')
    result = dict(schema='p1-kinematic-screen-v1',split=args.split,episodes=len(seen),frames=count,
        evidence='Nonlinear FK and differential IK; no contacts, collisions, dynamics, policy, or simulator. Cannot authorize P3.',
        reference='Raw body twist integrated in SE2 and measured joint positions. Up to 0.001 rad numerical limit clipping logged. Highest-displacement feasible windows on a four-frame stride, top five attempted.',
        predictor='8-step linear QP with slack, effort coefficient .02. Directional demand uses six translation components and eight LPs at onset. Lower is better. QP values are not controller outcomes.',
        controller='Independent bounded IK with exact SE2 integration. base_nominal suppresses base corrections only. Recovery requires the full shrinking componentwise envelope. Summary denominators require both normal controls to pass. Pairs within episodes are correlated.',
        pose_tolerance_m=.0001, pose_tolerance_rad=.0005, scale=SCALE.tolist(),
        envelope=ENVELOPE.tolist(),dt=DT,hold_ticks=D,recovery_ticks=K,
        max_fd_error=fd,manifest_sha256=sha(manifest),urdf_sha256=URDF_SHA,registry_sha256=reg.sha256,
        pairs=len(records),rejected=rejected,summary=summary(records),
        stage_summary={s:summary([w for w in records if w['stage']==s]) for s in (DOOR,GRASP)},
        rows=records)
    path = Path(os.environ['MEMORY_VLA_RESULT_DIR'])/'p1_recovery.json'
    path.write_text(json.dumps(result,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},allow_nan=False),flush=True)
    if not records:
        raise RuntimeError('No matching feasible bimanual reference and alternative')


if __name__=='__main__':
    main()
