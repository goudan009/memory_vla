"""CPU-only archive of actual v108 takeover traces; no rollout or refitting."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .behavior_diagnostics import relative_pose, write_report
from benchmarks.b1k2026.simulation.behavior_takeover import sha,EVIDENCE


def export(paths,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    reference_path=EVIDENCE/'single-train-reference-v105b/reference.json'
    reference=json.loads(reference_path.read_text())
    refs=reference['references']
    entries=[];archives=[];plans=set()
    for path in map(Path,paths):
        r=json.loads(path.read_text());spec=r['spec']
        plans.add(spec.get('plan'))
        trace=path.with_suffix('.jsonl')
        trace_sha=sha(trace)
        terminal_complete=bool(r.get('trace_sha256'))
        if terminal_complete and trace_sha!=r['trace_sha256']:raise ValueError('terminal trace digest mismatch')
        phases=['original_control','policy']
        for phase in phases:
            samples=[s for s in r['samples'] if s['phase']==phase]
            if not samples:continue
            ticks=[s['control_tick'] for s in samples]
            if ticks!=list(range(len(ticks))):raise ValueError('restored0/contiguous actual ticks required')
            states=[s['physical_state'] for s in samples];n=len(states);steps=n-1
            a=dict(control_tick=np.array(ticks),time_s=np.array(ticks)*r['runtime_dt']['control'],
                joint_positions=np.array([s['joint_positions'] for s in states]),
                joint_velocities=np.array([s['joint_velocities'] for s in states]),
                bag_xyz_m=np.array([s['object_poses']['bag']['position'] for s in states]),
                held=np.array([np.nan if s['truth']['grasp_unknown'] else float(s['truth']['held']) for s in states]),
                grasp_unknown=np.array([s['truth']['grasp_unknown'] for s in states]),
                on_bar=np.array([s['truth']['on_bar'] for s in states]),
                inside=np.array([s['truth']['inside'] for s in states]),
                action_tick=np.array(ticks[1:]),applied_action=np.array([s['action'] for s in samples[1:]]).reshape((-1,23)))
            if phase=='policy':a['applied_post_te_action']=a['applied_action'].copy()
            hz=1/r['runtime_dt']['control'];a['bag_lift_m']=a['bag_xyz_m'][:,2]-a['bag_xyz_m'][0,2]
            a['off_support']=~a['on_bar']
            a['joint_acceleration']=np.diff(a['joint_velocities'],axis=0)*hz
            a['joint_jerk']=np.diff(a['joint_velocities'],axis=0,n=2)*hz**2
            mapping=states[0]['joint_mapping']
            if any(s['joint_mapping']!=mapping for s in states):raise ValueError('runtime joint mapping changed')
            bounded=np.array([j['has_limit'] for j in mapping]);lo=np.array([j['lower'] for j in mapping]);hi=np.array([j['upper'] for j in mapping])
            margin=np.minimum(a['joint_positions']-lo,hi-a['joint_positions']);margin[:,~bounded]=np.nan
            a['joint_limit_margin']=margin
            row=dict(model=spec['model'],phase=phase,source_episode_id=8000,split='train',seed=spec['seed'],
                snapshot_sha256=spec['snapshot_sha256'],checkpoint_sha256=spec['policy']['checkpoint_sha256'],
                report=str(path),report_sha256=sha(path),trace_sha256=trace_sha,terminal_complete=terminal_complete,
                valid=r['valid'] if phase=='policy' else r.get('original_control',{}).get('success',False),
                success=r['success'] if phase=='policy' else r.get('original_control',{}).get('success'),
                control_steps=steps,samples_including_restored=n,
                held_true=int(np.nansum(a['held'][1:])),held_known=int(np.isfinite(a['held'][1:]).sum()),
                grasp_unknown=int(a['grasp_unknown'][1:].sum()),
                off_support_true=int(a['off_support'][1:].sum()),off_support_known=steps,
                max_lift_m=float(a['bag_lift_m'].max()),final_lift_m=float(a['bag_lift_m'][-1]),
                action_semantics='original recorded demonstration action' if phase=='original_control' else 'post-temporal-ensemble model action',
                action_difference_rms_by_channel=(np.sqrt(np.mean(np.diff(a['applied_action'],axis=0)**2,axis=0)).tolist() if steps>1 else None),
                out_of_limit_joint_samples=int((margin[1:]<0).sum()),bounded_joint_samples=steps*int(bounded.sum()),
                joint_mapping=mapping,arms={},inference_rng_seed=spec['inference_rng_seed'],
                physical_tcp=None,contact_points=None,thresholds=None,reference_demonstration_count=1)
            if not terminal_complete:
                row.update(valid=False,success=None,
                    gap='raw worker exited during upstream context-manager shutdown; partial measurements only, not a valid terminal episode')
            for arm in ('left','right'):
                geometry=[s['grasp_frames'].get(arm) for s in states]
                poses=[relative_pose(s['object_poses']['bag'],g) if g else (np.full(3,np.nan),np.full((3,3),np.nan)) for s,g in zip(states,geometry)]
                xyz=np.array([p[0] for p in poses]);rot=np.array([p[1] for p in poses])
                contacts=np.array([np.nan if s['physical_contacts'].get(arm,{}).get('both_fingers_touching_bag') is None else float(s['physical_contacts'][arm]['both_fingers_touching_bag']) for s in states])
                a[arm+'_object_from_grasp_xyz_m']=xyz;a[arm+'_object_from_grasp_rotation']=rot
                a[arm+'_grasp_to_bag_origin_distance_m']=np.linalg.norm(xyz,axis=1)
                a[arm+'_two_finger_contact']=contacts
                summary=dict(geometry_known=int(np.isfinite(xyz[1:]).all(axis=1).sum()),
                    contact_known=int(np.isfinite(contacts[1:]).sum()),two_finger_contact_true=int(np.nansum(contacts[1:])))
                summary.update(initial_grasp_to_bag_origin_distance_m=float(np.linalg.norm(xyz[0])),
                    min_grasp_to_bag_origin_distance_m=float(np.nanmin(np.linalg.norm(xyz,axis=1))),
                    final_grasp_to_bag_origin_distance_m=float(np.linalg.norm(xyz[-1])))
                ref=next((x for x in refs if x['arm']==arm),None)
                if ref:
                    expected=ref['object_from_grasp']
                    if any(g and g['frame_id']!=expected['frame_id'] for g in geometry):raise ValueError('reference geometry frame mismatch')
                    delta=xyz-np.array(expected['position']);distance=np.linalg.norm(delta,axis=1)
                    angle=np.full(n,np.nan);valid=np.isfinite(rot).all(axis=(1,2))
                    angle[valid]=Rotation.from_matrix(np.array(expected['rotation_matrix']).T@rot[valid]).magnitude()
                    a[arm+'_reference_signed_delta_m']=delta;a[arm+'_reference_distance_m']=distance;a[arm+'_reference_angle_rad']=angle
                    summary.update(min_reference_distance_m=float(np.nanmin(distance)),
                        final_reference_distance_m=float(distance[-1]),final_reference_signed_delta_m=delta[-1].tolist(),
                        final_reference_angle_rad=float(angle[-1]))
                row['arms'][arm]=summary
            target=output/(spec['model']+'-'+phase+'.npz');np.savez_compressed(target,**a)
            with np.load(target,allow_pickle=False) as check:
                for k,v in a.items():np.testing.assert_equal(check[k],v)
            row.update(archive=target.name,archive_sha256=sha(target));entries.append(row);archives.append(a)
    semantics=('earlier TRAIN8000 frame1740, one seed42 with explicit per-tick42+tick inference schedule; feasibility only, no generalized model ranking'
               if plans=={'v109'} else 'single train8000 frame2012, one simulation seed42; inference RNG uncontrolled; feasibility only, no generalized model ranking')
    write_report(output/'summary.json',dict(entries=entries,reference=str(reference_path),reference_sha256=sha(reference_path),semantics=semantics))
    with (output/'per-state.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','phase','state','seed','valid','success','steps','held_true','held_known','unknown','off_support_true','off_support_known','max_lift_m','final_lift_m','right_contact_true','right_contact_known','right_min_bag_origin_distance_m','right_final_bag_origin_distance_m','limit_exceedances','bounded_joint_samples'])
        for e in entries:w.writerow([e['model'],e['phase'],8000,e['seed'],e['valid'],e['success'],e['control_steps'],e['held_true'],e['held_known'],e['grasp_unknown'],e['off_support_true'],e['off_support_known'],e['max_lift_m'],e['final_lift_m'],e['arms']['right']['two_finger_contact_true'],e['arms']['right']['contact_known'],e['arms']['right']['min_grasp_to_bag_origin_distance_m'],e['arms']['right']['final_grasp_to_bag_origin_distance_m'],e['out_of_limit_joint_samples'],e['bounded_joint_samples']])
    plot(output,entries,archives)
    policy=[(e,a) for e,a in zip(entries,archives) if e['phase']=='policy' and e['valid']]
    paired=None
    if len(policy)==2:
        (left,a),(right,b)=policy
        if (left['snapshot_sha256'],left['seed'])!=(right['snapshot_sha256'],right['seed']):raise ValueError('pair start mismatch')
        n=min(len(a['control_tick']),len(b['control_tick']))
        paired=dict(left=left['model'],right=right['model'],common_samples_including_restore=n,
            max_lift_difference_right_minus_left_m=float(b['bag_lift_m'][:n].max()-a['bag_lift_m'][:n].max()),
            action_difference_rms_by_channel=np.sqrt(np.mean((b['applied_post_te_action'][:n-1]-a['applied_post_te_action'][:n-1])**2,axis=0)).tolist(),
            causal=False,reason=('one training state; explicit noise seed schedule, actual noise SHA pairing must be audited separately; no statistical significance'
                                if plans=={'v109'} else 'one train state; unpaired inference flow RNG; no statistical significance'))
    write_report(output/'paired.json',dict(pair=paired))
    write_report(output/'manifest.json',dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.iterdir())]))
    return entries


def plot(output,entries,archives):
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    for e,a in zip(entries,archives):
        panels=[('bag lift (m)',a['bag_lift_m']),('assisted held',a['held']),('grasp unknown',a['grasp_unknown'])]
        if 'off_support' in a:panels.append(('off countertop (original on_bar predicate false)',a['off_support']))
        elif 'on_bar' in a:panels.append(('off countertop (original on_bar predicate false)',~a['on_bar']))
        for arm in ('left','right'):
            panels.append((arm+' physical two-finger rigid-link contact',a[arm+'_two_finger_contact']))
            if arm+'_grasp_to_bag_origin_distance_m' in a:
                panels.append((arm+' collision-support center to bag origin distance (m)',a[arm+'_grasp_to_bag_origin_distance_m']))
            if arm+'_reference_distance_m' in a:
                panels.extend([(arm+' distance to ONE train success reference (m)',a[arm+'_reference_distance_m']),
                    (arm+' reference SO(3) angle (rad)',a[arm+'_reference_angle_rad'])])
                for i,axis in enumerate('xyz'):panels.append((arm+' signed reference '+axis+' (bag coordinates,m)',a[arm+'_reference_signed_delta_m'][:,i]))
        for field in ('joint_velocities','joint_acceleration','joint_jerk','joint_limit_margin','applied_action'):
            values=a[field]
            for i in range(values.shape[1]):
                v=np.pad(values[:,i],(len(a['control_tick'])-len(values),0),constant_values=np.nan)
                panels.append((field+' channel '+str(i),v))
        svg=ET.Element('{'+ns+'}svg',width='1080',height=str(70+125*len(panels)))
        def node(tag,**attrs):return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
        node('rect',width='100%',height='100%',fill='white')
        node('text',x=20,y=25,font_size=16).text=e['model']+' '+e['phase']+' train8000; feasibility only; actual30Hz'
        for i,(label,values) in enumerate(panels):
            values=np.asarray(values,dtype=float);good=np.isfinite(values);x,y,w,h=70,70+125*i,940,75
            node('text',x=x,y=y-10,font_size=12).text=label+f' valid {good.sum()}/{len(values)}'
            node('rect',x=x,y=y,width=w,height=h,fill='none',stroke='#ccc')
            if not good.any():continue
            lo=float(values[good].min());hi=float(values[good].max());span=max(hi-lo,1e-12)
            points=' '.join(f'{x+t/max(len(values)-1,1)*w:.2f},{y+h-(v-lo)/span*h:.2f}' for t,v in enumerate(values) if np.isfinite(v))
            node('polyline',points=points,fill='none',stroke='#2166ac')
            node('text',x=x,y=y+h+15,font_size=10).text=f'control ticks 0..{len(values)-1}; range {lo:.5g}..{hi:.5g}; absent/derivative prefix=NaN'
        ET.ElementTree(svg).write(output/(e['model']+'-'+e['phase']+'.svg'),encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(export(args.reports,args.output),ensure_ascii=False)[:4000])
