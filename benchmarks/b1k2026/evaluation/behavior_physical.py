"""Summarize actual instrumented readbacks without inventing missing fields."""
import json
from pathlib import Path

import numpy as np

from .behavior_batch import sha
from .behavior_diagnostics import held_value, relative_pose


def summarize(path):
    path=Path(path)
    report=json.loads(path.read_text())
    samples=report['samples']
    frames=[s['frame'] for s in samples]
    if frames != sorted(set(frames)):
        raise ValueError('missing unique monotonic source-frame binding')
    states=[s['physical_state'] for s in samples]
    if any(s['frame']!=row['frame'] for s,row in zip(states,samples)):
        raise ValueError('physical/source frame mismatch')
    output=dict(source_report=str(path),source_report_sha256=sha(path),
        source=report['source'],source_sha256=report['source_sha256'],assets=report['assets'],
        semantics=report['semantics'],samples=len(samples),passed_readback=report['passed'],
        control_hz=None,physical_contacts_original_30hz=False,arms={},preliminary_reference_candidates=[],
        reference_scales=None,reference_thresholds=None,
        gap='1000Hz post-load propagation is not native 30Hz closed-loop certification')
    native='one initial exact-source restore' in report['semantics']
    dt=report.get('runtime_dt',{}).get('control')
    if native and isinstance(dt,(float,int)) and dt>0:
        output.update(control_hz=1/dt,physical_contacts_original_30hz=abs(dt-1/30)<1e-9,
            restore_verified=report.get('restore_verified',False),
            gap=None if report.get('restore_verified') else 'native remainder not certified; no successful-train reference')
    if not samples:
        return output
    held=[held_value(s) for s in states]
    z=np.asarray([s['object_poses']['bag']['position'][2] for s in states])
    output.update(held_known=sum(v is not None for v in held),held_true=sum(v is True for v in held),
        held_unknown=sum(v is None for v in held),
        bag_max_lift_from_first_sample_m=float((z-z[0]).max()),
        curves=dict(source_frame=frames,held=held,bag_lift_from_first_sample_m=(z-z[0]).tolist()),
        gaps=sorted({g for row in samples for g in row.get('gaps',[])}))
    arms=sorted({arm for s in states for arm in s.get('grasp_frames',{})})
    for arm in arms:
        geometry=[s.get('grasp_frames',{}).get(arm) for s in states]
        contacts=[s.get('physical_contacts',{}).get(arm,{}).get('both_fingers_touching_bag') for s in states]
        poses=[]
        for row,s,g in zip(samples,states,geometry):
            if g is None:
                poses.append(None)
                continue
            xyz,rot=relative_pose(s['object_poses']['bag'],g)
            poses.append(dict(position=xyz.tolist(),rotation_matrix=rot.tolist(),frame_id=g['frame_id']))
            # Evidence for a candidate only: source split + actual held and off support.
            # No distance/angular acceptance threshold is inferred from this event.
            if (native and report.get('restore_verified') is True and report['source']['split']=='train' and
                    s.get('grasp_by_arm',{}).get(arm)=='1' and s['truth'].get('held') is True and
                    s['truth'].get('grasp_unknown') is False and s['truth'].get('on_bar') is False):
                output['preliminary_reference_candidates'].append(dict(arm=arm,frame=row['frame'],
                    object_from_grasp=poses[-1],physical_both_fingers_touching=contacts[len(poses)-1],
                    evidence='certified native train remainder, assisted held + off support; not synonymous with dual-finger contact'))
        output['arms'][arm]=dict(geometry_valid=sum(g is not None for g in geometry),
            geometry_total=len(states),frame_ids=sorted({g['frame_id'] for g in geometry if g}),
            contact_known=sum(v is not None for v in contacts),
            both_fingers_touching=sum(v is True for v in contacts),contact_total=len(states),
            object_from_grasp=poses,physical_both_fingers_touching=contacts)
    # Runtime mapping is per-sample, not retroactively attached to old rollouts.
    maps=[s.get('joint_mapping') for s in states]
    consistent=all(m==maps[0] for m in maps) and maps[0] is not None
    output['joint_mapping_consistent']=consistent
    output['joint_limit_curves']=None
    if consistent:
        mapping=maps[0]
        q=np.asarray([s['joint_positions'] for s in states])
        if [j['index'] for j in mapping]!=list(range(q.shape[1])):
            raise ValueError('joint mapping does not cover actual ordered positions')
        lo=np.asarray([j['lower'] for j in mapping]);hi=np.asarray([j['upper'] for j in mapping])
        bounded=np.asarray([j.get('has_limit',False) for j in mapping])&np.isfinite(lo)&np.isfinite(hi)&(hi>lo)
        margins=np.minimum(q-lo,hi-q)
        output['joint_mapping']=mapping
        output['joint_limit_curves']=[dict(name=j['name'],index=i,bounded=bool(bounded[i]),
            margin=[float(v) for v in margins[:,i]] if bounded[i] else None,
            out_of_limit=[bool(v<0) for v in margins[:,i]] if bounded[i] else None)
            for i,j in enumerate(mapping)]
    return output


def export(path,output):
    """Archive actual physical curves, with NaN only for explicitly missing data."""
    from .behavior_diagnostics import write_report
    import xml.etree.ElementTree as ET
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=json.loads(Path(path).read_text());result=summarize(path)
    states=[row['physical_state'] for row in report['samples']]
    write_report(output/'summary.json',result)
    if not states:return result
    n=len(states);curves=result['curves']
    numeric=dict(source_frame=np.asarray(curves['source_frame'],dtype=int),
        held=np.asarray([np.nan if v is None else v for v in curves['held']],dtype=float),
        bag_lift_m=np.asarray(curves['bag_lift_from_first_sample_m']),
        joint_positions=np.asarray([s['joint_positions'] for s in states]),
        joint_velocities=np.asarray([s['joint_velocities'] for s in states]))
    hz=result['control_hz']
    if hz:
        numeric.update(elapsed_control_seconds=np.arange(n)/hz,
            joint_acceleration=np.diff(numeric['joint_velocities'],axis=0)*hz,
            joint_jerk=np.diff(numeric['joint_velocities'],n=2,axis=0)*hz**2)
    panels=[('bag lift m',numeric['bag_lift_m']),('assisted held',numeric['held'])]
    if hz:
        for field in ('joint_velocities','joint_acceleration','joint_jerk'):
            values=numeric[field]
            # Align derivatives to their latest actual observation sample.
            padded=np.pad(values,((n-len(values),0),(0,0)),constant_values=np.nan)
            for ch in range(values.shape[1]):
                panels.append((f'{field} joint {ch} (native joint units / s derivatives)',padded[:,ch]))
    for arm,row in result['arms'].items():
        poses=row['object_from_grasp']
        xyz=np.asarray([p['position'] if p else [np.nan]*3 for p in poses])
        rot=np.asarray([p['rotation_matrix'] if p else np.full((3,3),np.nan) for p in poses])
        contact=np.asarray([np.nan if v is None else v for v in row['physical_both_fingers_touching']],dtype=float)
        numeric.update({arm+'_object_from_grasp_xyz_m':xyz,arm+'_object_from_grasp_rotation':rot,
            arm+'_dual_finger_contact':contact})
        for i,label in enumerate('xyz'):panels.append((arm+' object-frame '+label+' m (absolute pose, not reference error)',xyz[:,i]))
        # Object-relative orientation itself is observable without a successful
        # reference; do not label angle-to-identity as grasp orientation error.
        for i in range(3):
            for j in range(3):panels.append((f'{arm} object-from-grasp rotation R{i}{j}',rot[:,i,j]))
        panels.append((arm+' dual-finger contact',contact))
    for row in result.get('joint_limit_curves') or []:
        if row['bounded']:
            values=np.asarray(row['margin'])
            numeric['joint_limit_margin_'+str(row['index'])]=values
            panels.append((row['name']+' limit margin (native joint units)',values))
    archive=output/'physical.npz';np.savez_compressed(archive,**numeric)
    with np.load(archive,allow_pickle=False) as check:
        assert set(check.files)==set(numeric)
        for key,value in numeric.items():np.testing.assert_equal(check[key],value)
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    svg=ET.Element('{'+ns+'}svg',width='1080',height=str(80+150*len(panels)))
    def node(tag,**attrs):return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    node('rect',width='100%',height='100%',fill='white')
    node('text',x=20,y=24,font_size=15).text='Actual native remainder' if hz else 'Recorded-state readback after 1000Hz propagation, NOT native 30Hz'
    node('text',x=20,y=48,font_size=12).text=f'{n} samples; missing=NaN/gaps; no successful-grasp thresholds inferred'
    for i,(label,values) in enumerate(panels):
        x,y,w,h=60,90+150*i,940,90
        valid=np.isfinite(values)
        node('text',x=x,y=y-10,font_size=12).text=f'{label} | valid {int(valid.sum())}/{n}'
        node('rect',x=x,y=y,width=w,height=h,fill='none',stroke='#ccc')
        if valid.any():
            lo=float(values[valid].min());hi=float(values[valid].max());span=max(hi-lo,1e-12)
            # Separate segments at missing values, never interpolate unknowns.
            segment=[]
            for j,v in enumerate(values):
                if np.isfinite(v):segment.append(f'{x+j/max(n-1,1)*w:.2f},{y+h-(v-lo)/span*h:.2f}')
                elif segment:
                    node('polyline',points=' '.join(segment),fill='none',stroke='#2166ac');segment=[]
            if segment:node('polyline',points=' '.join(segment),fill='none',stroke='#2166ac')
            node('text',x=x,y=y+h+15,font_size=11).text=f'source frames {curves["source_frame"][0]}..{curves["source_frame"][-1]}; range {lo:.6g}..{hi:.6g}'
    ET.ElementTree(svg).write(output/'physical.svg',encoding='utf-8',xml_declaration=True)
    if result['preliminary_reference_candidates']:
        write_report(output/'preliminary-reference.json',dict(schema='task40-grasp-reference-evidence-v1',
            source='certified_successful_train_remainder',preliminary=True,
            demonstration_count=1,source_episode_id=report['source']['episode'],
            raw_sha256=report['source']['raw']['sha256'],native_report_sha256=sha(path),
            source_action_sha256=report.get('source_action_sha256'),
            control_hz=hz,restore_verified=report.get('restore_verified'),
            verification=report.get('verification'),
            samples=result['preliminary_reference_candidates'],
            position_scale_m=None,angle_scale_rad=None,thresholds=None,
            not_compatible_with_scaled_distance_api=True,
            note='One demonstration is preliminary evidence only; no invented scales or thresholds, no heldout fitting.'))
    write_report(output/'manifest.json',dict(source=str(path),source_sha256=sha(path),
        files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.iterdir())]))
    return result
