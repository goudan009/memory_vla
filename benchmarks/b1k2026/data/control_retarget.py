"""Offline bounded right-arm retarget of a completed native expert trace.

This produces candidate right-arm commands, NOT a training dataset or proof of
physical success. Frozen-body render/physics replay must regenerate observations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from .control_scope import ControlScope
from benchmarks.b1k2026.kinematic_geometry_inputs import axis_rotation, urdf_origin, transform
from benchmarks.b1k2026.evaluation.behavior_diagnostics import rotation

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def pose(row):
    return transform(rotation(row['quaternion']),np.asarray(row['position'],dtype=float))

class Chain:
    def __init__(self,urdf,root,tip,names):
        tree=ET.parse(urdf).getroot()
        incoming={j.find('child').attrib['link']:j for j in tree.findall('joint')}
        self.parts=[];self.names=tuple(names);seen=set()
        while tip!=root:
            if tip in seen or tip not in incoming:
                raise ValueError('tip not reachable from specified base link')
            seen.add(tip);j=incoming[tip];name=j.attrib['name'];kind=j.attrib['type']
            axis_el=j.find('axis')
            axis=np.asarray([float(v) for v in (axis_el.get('xyz') if axis_el is not None else '1 0 0').split()])
            if kind not in ('fixed','revolute','continuous','prismatic'):
                raise ValueError('unsupported joint '+name)
            if kind!='fixed' and (name not in names or j.find('mimic') is not None or np.linalg.norm(axis)<1e-9):
                raise ValueError('unmapped/mimic movable joint '+name)
            limit=j.find('limit')
            bounds=(float(limit.attrib['lower']),float(limit.attrib['upper'])) if kind in ('revolute','prismatic') else None
            self.parts.append((name,kind,urdf_origin(j.find('origin')),(axis/np.linalg.norm(axis) if kind!='fixed' else np.zeros(3)),bounds))
            tip=j.find('parent').attrib['link']
        self.parts.reverse()
    def fk(self,q):
        t=np.eye(4)
        for name,kind,origin,axis,_ in self.parts:
            t=t@origin
            if kind=='fixed':continue
            v=q[self.names.index(name)]
            t=t@(transform(np.eye(3),axis*v) if kind=='prismatic' else transform(axis_rotation(axis,v),np.zeros(3)))
        return t

def pose_error(actual,target):
    from scipy.spatial.transform import Rotation
    return np.r_[actual[:3,3]-target[:3,3],Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec()]

def initial_ik_seed(measured,lo,hi,atol=1e-5):
    """Project only numerical measured-state overshoot; never extend bounds."""
    measured,lo,hi=map(lambda x:np.asarray(x,dtype=float),(measured,lo,hi))
    if measured.shape!=lo.shape or lo.shape!=hi.shape or not all(np.isfinite(x).all() for x in (measured,lo,hi)) or np.any(lo>=hi):
        raise ValueError('invalid joint limit contract')
    seed=np.clip(measured,lo,hi)
    if np.max(np.abs(seed-measured))>atol:
        raise ValueError('measured joint exceeds hard bound beyond numeric tolerance')
    return seed,float(np.max(np.abs(seed-measured)))


def solve_step(fk,target,previous,lo,hi,max_delta=.10):
    from scipy.optimize import least_squares
    lo=np.maximum(lo,previous-max_delta);hi=np.minimum(hi,previous+max_delta)
    if np.any(lo>=hi) or np.any(previous<lo) or np.any(previous>hi):
        raise ValueError('empty bounded IK interval')
    best=None
    # Retain original balanced solution when it passes. If not, try a
    # finite position/rotation tradeoff search under identical hard bounds.
    # Selection minimizes the worst normalized error, never relaxes a gate.
    for w in (.15,.075,.04,.25,.4):
        def residual(q):
            e=pose_error(fk(q),target)
            return np.r_[e[:3],w*e[3:],.0005*(q-previous)]
        sol=least_squares(residual,previous,bounds=(lo,hi),max_nfev=80,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        e=pose_error(fk(sol.x),target)
        m,rad=float(np.linalg.norm(e[:3])),float(np.linalg.norm(e[3:]))
        score=max(m/.01,rad/np.deg2rad(5.))
        if best is None or score<best[0]:best=(score,sol.x,m,rad)
        if score<=1.:break
    return best[1:]

def native_trace(report_path):
    report_path=Path(report_path)
    report=json.loads(report_path.read_text())
    trace=report_path.with_suffix('.jsonl')
    if (report.get('valid') is not True or report.get('success') is not True
            or report.get('passed') is not True or report.get('trace_sha256')!=sha(trace)
            or report.get('original_control',{}).get('goal_hold',0)<3):
        raise ValueError('completed successful original native trace required')
    rows=[json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    samples=[r for r in rows if r['event'] in ('restored','step')]
    if (not samples or samples[0]['event']!='restored' or rows[-1]['event']!='terminal'
            or rows[-1].get('success') is not True or len(samples)!=report['actual_control_actions']+1
            or [r['control_tick'] for r in samples]!=list(range(len(samples)))):
        raise ValueError('unaligned or incomplete expert trace')
    return report,samples

def select_approach_start(samples,arm):
    """First 20–30cm bag-origin crossing, unheld, known no finger contact.

    Bag origin is only a distance proxy, not surface clearance. Do not select
    by IK success or by shortening to the contact tail.
    """
    first_held=next((i for i,row in enumerate(samples)
                    if row['physical_state']['truth']['held']),len(samples))
    for i,row in enumerate(samples[:first_held]):
        state=row['physical_state'];f=state['grasp_frames'][arm]
        if not f or state['truth']['grasp_unknown'] or not state['truth']['on_bar'] or not state['truth']['open']:
            continue
        contact=state['physical_contacts'][arm]
        fingers=contact.get('fingers',[])
        if len(fingers)!=2 or not all(x.get('known') is True and x.get('pairs')==[] for x in fingers):
            continue
        d=float(np.linalg.norm(np.asarray(f['position'])-np.asarray(state['object_poses']['bag']['position'])))
        if .20<=d<=.30 and first_held-i>=30:
            return i
    raise ValueError('no eligible unheld noncontact 20–30cm start with >=30 controls before grasp')


def solve_anchored_path(fk,targets,anchor,seed,lo,hi):
    """Continuous path in both directions from a measured feasible grasp pose."""
    n=len(targets)
    if not 0<=anchor<n:raise ValueError('invalid path anchor')
    q=np.empty((n,len(seed)));errors=np.empty((n,2))
    q[anchor]=seed
    e=pose_error(fk(seed),targets[anchor])
    errors[anchor]=np.linalg.norm(e[:3]),np.degrees(np.linalg.norm(e[3:]))
    for direction,indices in ((-1,range(anchor-1,-1,-1)),(1,range(anchor+1,n))):
        for i in indices:
            q[i],m,rad=solve_step(fk,targets[i],q[i-direction],lo,hi)
            errors[i]=m,np.degrees(rad)
    return q,errors


def resample_poses(targets,factor):
    from scipy.spatial.transform import Rotation,Slerp
    if factor not in (1,2,4):raise ValueError('invalid time stretch')
    if factor==1:return list(targets)
    times=np.arange(len(targets),dtype=float)
    new=np.arange((len(targets)-1)*factor+1,dtype=float)/factor
    positions=np.array([t[:3,3] for t in targets])
    rot=Slerp(times,Rotation.from_matrix(np.array([t[:3,:3] for t in targets])))(new).as_matrix()
    xyz=np.stack([np.interp(new,times,positions[:,i]) for i in range(3)],axis=1)
    return [transform(r,p) for r,p in zip(rot,xyz)]


def retarget(report_path,urdf,root,arm='right',start_mode='original',fixed_body_mode='start',anchor_offset=0,time_stretch=1):
    report,samples=native_trace(report_path)
    if arm!='right':raise ValueError('first pilot is right arm only')
    states=[r['physical_state'] for r in samples]
    mapping=states[0]['joint_mapping']
    names=[j['name'] for j in mapping]
    if [j['index'] for j in mapping]!=list(range(len(names))) or len(set(names))!=len(names):
        raise ValueError('invalid physical joint ordering')
    q=np.asarray([r['joint_positions'] for r in states],dtype=float)
    if q.shape!=(len(states),len(names)) or not np.isfinite(q).all():
        raise ValueError('invalid joint trajectory')
    frames=[r['grasp_frames'][arm] for r in states]
    if any(not f for f in frames) or len({f['definition']['parent_link'] for f in frames})!=1:
        raise ValueError('missing or changing measured gripper frame')
    if states[0]['truth']['held'] or states[0]['truth']['grasp_unknown']:
        raise ValueError('initial state already held or unknown')
    # The measured finger-support center moves with aperture. Recover the
    # actual common parent-link pose using its measured per-frame local offset.
    targets=[]
    for f in frames:
        rot=rotation(f['quaternion'])
        centers=np.asarray(f['measured_inner_centers_parent'],dtype=float)
        if centers.shape!=(2,3) or not np.isfinite(centers).all():raise ValueError('invalid measured support centers')
        targets.append(transform(rot,np.asarray(f['position'])-rot@centers.mean(0)))
    chain=Chain(urdf,root,frames[0]['definition']['parent_link'],names)
    base=[pose(r['robot_pose']) for r in states]
    checks=np.asarray([pose_error(b@chain.fk(v),target) for b,v,target in zip(base,q,targets)])
    check_m=float(np.linalg.norm(checks[:,:3],axis=1).max())
    check_rad=float(np.linalg.norm(checks[:,3:],axis=1).max())
    result=dict(schema='right-arm-retarget-candidate-v1',source_report_sha256=sha(report_path),
        source_trace_sha256=report['trace_sha256'],urdf_sha256=sha(urdf),root=root,scope=ControlScope.preset('right_only').as_dict(),
        source_steps=len(samples)-1,source_episode_id=report['spec']['source_episode_id'],
        initial_grasp_center_to_bag_origin_m=float(np.linalg.norm(np.asarray(frames[0]['position'])-np.asarray(states[0]['object_poses']['bag']['position']))),
        initial_right_contact=states[0]['physical_contacts'][arm],reference_fk_max_m=check_m,
        reference_fk_max_deg=float(np.degrees(check_rad)),execution_verified=False,training_ready=False,
        tolerances=dict(position_m=.01,orientation_deg=5.,step_rad=.10),
        notes='World parent-link trajectory, fixed initial body; no collision checking or physical success claim')
    if check_m>.02 or check_rad>np.deg2rad(3):
        return dict(result,kinematic_candidate=False,reason='reference FK/world pose mismatch',commands=[])
    start=0 if start_mode=='original' else select_approach_start(samples,arm) if start_mode=='approach' else None
    if start is None:raise ValueError('unknown start mode')
    result.update(start_mode=start_mode,start_control_tick=start,
        start_action_index=states[start]['frame'],original_source_steps=len(samples)-1,
        source_steps=len(samples)-1-start,
        initial_grasp_center_to_bag_origin_m=float(np.linalg.norm(np.asarray(frames[start]['position'])-np.asarray(states[start]['object_poses']['bag']['position']))),
        initial_right_contact=states[start]['physical_contacts'][arm])
    # Use actual controller joint names if available in the certified trace;
    # the gripper-parent chain must have seven right arm revolute joints.
    right=[name for name,kind,_,_,_ in chain.parts if kind in ('revolute','continuous') and 'right' in name.lower() and 'arm' in name.lower()]
    if len(right)!=7:raise ValueError('right arm joint names not unambiguously mapped: '+str(right))
    idx=[names.index(n) for n in right]
    bounds={name:limit for name,_,_,_,limit in chain.parts}
    lo=np.array([max(mapping[i]['lower'],bounds[n][0]) for n,i in zip(right,idx)])
    hi=np.array([min(mapping[i]['upper'],bounds[n][1]) for n,i in zip(right,idx)])
    if fixed_body_mode not in ('start','grasp_anchor'):
        raise ValueError('unknown fixed body mode')
    if fixed_body_mode=='grasp_anchor':
        if start_mode!='approach':raise ValueError('grasp anchor requires noncontact approach start')
        held=next((i for i,row in enumerate(states) if row['truth']['held']),None)
        if held is None or held<=start:raise ValueError('missing valid grasp anchor')
        if type(anchor_offset) is not int or not 0<=anchor_offset<=60:raise ValueError('invalid anchor offset')
        anchor=held-1-anchor_offset
        if anchor<start:raise ValueError('anchor before approach')
        # Reconstruct a new fixed-body initial configuration, not the original
        # snapshot. Never claim that the resulting scene has been validated.
        fixed_index=anchor
    else:
        anchor=start;fixed_index=start
    previous,projection=initial_ik_seed(q[anchor,idx],lo,hi)
    result.update(initial_seed_projection_rad=projection,initial_seed_tolerance_rad=1e-5,
        fixed_body_mode=fixed_body_mode,fixed_body_source_frame=states[fixed_index]['frame'],
        anchor_source_frame=states[anchor]['frame'],anchor_offset=anchor_offset,requires_new_initial_configuration=fixed_body_mode!='start')
    def fk(x):
        fixed=q[fixed_index].copy();fixed[idx]=x
        return base[fixed_index]@chain.fk(fixed)
    expanded=resample_poses(targets[start:],time_stretch)
    trajectory,all_errors=solve_anchored_path(fk,expanded,(anchor-start)*time_stretch,previous,lo,hi)
    commands=[]
    source_indices=[]
    for i,position in enumerate(trajectory[1:]):
        row=samples[start+1+i//time_stretch]
        command=np.asarray(row['action'],dtype=float)
        if command.shape!=(23,) or not np.isfinite(command).all():raise ValueError('invalid source physical action')
        commands.append([*position.tolist(),float(command[22])])
        source_indices.append(row['source_action_index'])
    result.update(time_stretch=time_stretch,control_steps=len(commands),source_action_indices=source_indices,
        temporal_semantics='same pose path with linear translation/Slerp interpolation, source gripper held per interval; rerender required')
    errors=all_errors[1:]
    bad=(errors[:,0]>.01)|(errors[:,1]>5.)
    initial_valid=bool(all_errors[0,0]<=.01 and all_errors[0,1]<=5.)
    initial_q=q[fixed_index].copy()
    initial_q[idx]=trajectory[0]
    return dict(result,kinematic_candidate=initial_valid and not bool(bad.any()),joint_names=right,
        initial_target_error=all_errors[0].tolist(),initial_target_valid=initial_valid,
        candidate_initial_robot_pose=states[fixed_index]['robot_pose'],
        candidate_initial_joint_names=names,candidate_initial_joint_positions=initial_q.tolist(),
        initial_gripper_state_requires_original_approach=True,
        commands=commands,errors=errors.tolist(),failed_steps=int(bad.sum()),
        max_position_error_m=float(errors[:,0].max()),max_orientation_error_deg=float(errors[:,1].max()),
        reason='requires native physical replay' if initial_valid and not bad.any() else 'bounded IK tolerance exceeded')

def search_anchors(report_path,urdf,root):
    reports=[]
    for offset in (0,10,20,40,60):
        try:
            item=retarget(report_path,urdf,root,start_mode='approach',fixed_body_mode='grasp_anchor',anchor_offset=offset)
        except ValueError as exc:
            reports.append(dict(anchor_offset=offset,error=str(exc)))
            continue
        reports.append(item)
        if item['kinematic_candidate']:break
    valid=[r for r in reports if 'failed_steps' in r]
    if not valid:raise ValueError('no anchor evaluated: '+str(reports))
    best=min(valid,key=lambda r:(not r['kinematic_candidate'],r['failed_steps']+(not r['initial_target_valid']),
        max(r['max_position_error_m']/.01,r['max_orientation_error_deg']/5.)))
    return dict(best,anchor_search=[{k:r[k] for k in ('anchor_offset','anchor_source_frame','kinematic_candidate',
        'initial_target_valid','failed_steps','max_position_error_m','max_orientation_error_deg','error') if k in r} for r in reports],
        selection='first feasible anchor, otherwise minimum failures; identical hard gates')


def search_retiming(report_path,urdf,root):
    attempts=[]
    for factor in (2,4):
        item=retarget(report_path,urdf,root,start_mode='approach',fixed_body_mode='grasp_anchor',
            time_stretch=factor)
        attempts.append(item)
        if item['kinematic_candidate']:break
    best=min(attempts,key=lambda r:(not r['kinematic_candidate'],
        r['failed_steps']/r['control_steps']+(not r['initial_target_valid']),
        max(r['max_position_error_m']/.01,r['max_orientation_error_deg']/5.)))
    return dict(best,retiming_search=[{k:r[k] for k in ('time_stretch','control_steps','kinematic_candidate',
        'failed_steps','max_position_error_m','max_orientation_error_deg')} for r in attempts])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--urdf',type=Path,required=True)
    p.add_argument('--root',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-mode',choices=('original','approach'),default='original')
    p.add_argument('--fixed-body-mode',choices=('start','grasp_anchor','anchor_search','retiming_search'),default='start')
    a=p.parse_args()
    if a.output.exists():p.error('refuse overwrite')
    result=(search_anchors(a.report,a.urdf,a.root) if a.fixed_body_mode=='anchor_search' else
        search_retiming(a.report,a.urdf,a.root) if a.fixed_body_mode=='retiming_search' else
        retarget(a.report,a.urdf,a.root,start_mode=a.start_mode,fixed_body_mode=a.fixed_body_mode))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ('commands','errors')},ensure_ascii=False))
if __name__=='__main__':main()
