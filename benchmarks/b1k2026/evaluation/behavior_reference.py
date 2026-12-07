"""Unscaled descriptive distances to certified train successes, never thresholds."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .behavior_batch import read, sha
from .behavior_diagnostics import write_report
from .behavior_physical import summarize


def references(paths):
    rows = []
    episodes = set()
    for path in paths:
        native = read(path)
        source = native['source']
        if (source['split'] != 'train' or source['episode'] not in (8000,8001,8002) or
                source['episode'] in episodes or not native['passed'] or
                not native.get('restore_verified') or not native['verification']['remainder_success']):
            raise ValueError('unique certified prespecified train success required')
        episodes.add(source['episode'])
        summary = summarize(path)
        # First true successful off-support frame per arm, no heldout selection.
        for arm in summary['arms']:
            candidates = [r for r in summary['preliminary_reference_candidates'] if r['arm']==arm]
            if candidates:
                first = candidates[0]
                rows.append(dict(source_episode_id=source['episode'],split='train',
                    native_report=str(path),native_report_sha256=sha(path),
                    raw_sha256=source['raw']['sha256'],source_action_sha256=native['source_action_sha256'],
                    assets=native['assets'],control_hz=summary['control_hz'],
                    selection='first native held=true, unknown=false, off_support=true frame in certified successful remainder',
                    **first))
    if not rows:
        raise ValueError('no actual successful train grasp reference')
    return rows


def compare_positions(xyz, rotations, reference):
    pose = reference['object_from_grasp']
    delta = xyz-np.asarray(pose['position'])
    angular = Rotation.from_matrix(np.asarray(pose['rotation_matrix']).T @ rotations).magnitude()
    return delta, np.linalg.norm(delta,axis=1), angular


def export(geometry_folder, native_reports, output):
    geometry_folder, output = Path(geometry_folder),Path(output)
    refs = references(native_reports)
    geometry = read(geometry_folder/'summary.json')
    if any(ref['assets']!=geometry['assets'] for ref in refs):
        raise ValueError('reference/reconstructed asset identity differs')
    output.mkdir(parents=True,exist_ok=False)
    write_report(output/'reference.json',dict(schema='behavior-unscaled-train-reference-v1',
        preliminary=True,demonstration_count=len({r['source_episode_id'] for r in refs}),
        references=refs,position_scale_m=None,angle_scale_rad=None,thresholds=None,
        note='At most three train demonstrations; descriptive reference only, no heldout calibration or successful-contact threshold.'))
    entries=[]
    for e in geometry['entries']:
        archive=geometry_folder/e['archive']
        if sha(archive)!=e['archive_sha256']:
            raise ValueError('reconstructed input changed')
        numeric=dict(np.load(archive,allow_pickle=False))
        result=[]
        for index,ref in enumerate(refs):
            arm=ref['arm']
            if geometry['validation'][arm]['frame_id']!=ref['object_from_grasp']['frame_id']:
                raise ValueError('reference frame definition differs')
            delta,distance,angle=compare_positions(numeric[arm+'_object_from_grasp_xyz_m'],
                numeric[arm+'_object_from_grasp_rotation'],ref)
            prefix=f'reference{index}'
            numeric.update({prefix+'_signed_object_deviation_m':delta,
                prefix+'_position_distance_m':distance,prefix+'_orientation_distance_rad':angle})
            nearest=int(np.argmin(distance))
            result.append(dict(reference_index=index,train_episode=ref['source_episode_id'],arm=arm,
                valid=len(distance),total=e['samples'],min_position_distance_m=float(distance[nearest]),
                nearest_tick=int(numeric['control_tick'][nearest]),
                signed_deviation_at_nearest_m=delta[nearest].tolist(),
                orientation_distance_at_position_nearest_rad=float(angle[nearest]),
                min_orientation_distance_rad=float(angle.min())))
        target=output/e['archive']
        np.savez_compressed(target,**numeric)
        with np.load(target,allow_pickle=False) as check:
            for k,v in numeric.items():np.testing.assert_equal(check[k],v)
        entries.append(dict(e,reference_metrics=result,archive_sha256=sha(target),
            historical_physical_contact_rate=None,historical_runtime_limit_rate=None))
    with (output/'per-state.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','source_episode_id','seed','train_reference','arm','valid','total',
            'min_position_distance_m','nearest_tick','signed_x_m','signed_y_m','signed_z_m','orientation_rad_at_position_nearest'])
        for e in entries:
            for r in e['reference_metrics']:
                writer.writerow([e['model'],e['source_episode_id'],e['seed'],r['train_episode'],r['arm'],r['valid'],r['total'],
                    r['min_position_distance_m'],r['nearest_tick'],*r['signed_deviation_at_nearest_m'],
                    r['orientation_distance_at_position_nearest_rad']])
    write_report(output/'summary.json',dict(entries=entries,references=refs,
        geometry_summary_sha256=sha(geometry_folder/'summary.json'),reference_sha256=sha(output/'reference.json'),
        semantics='position norm and SO(3) geodesic to each actual train first-success pose; no scaling, filtering, threshold or pooled score',
        source_sha256=sha(Path(__file__)),preliminary=True,thresholds=None))
    pairs=[]
    for episode in sorted({e['source_episode_id'] for e in entries}):
        selected=[e for e in entries if e['source_episode_id']==episode]
        if len({(e['seed'],e['state_ref']) for e in selected})!=1:
            raise ValueError('reference comparison paired start differs')
        for left,right in combinations(selected,2):
            n=min(left['samples'],right['samples'])
            with np.load(output/left['archive'],allow_pickle=False) as a,np.load(output/right['archive'],allow_pickle=False) as b:
                np.testing.assert_array_equal(a['control_tick'][:n],b['control_tick'][:n])
                metrics=[]
                for index,ref in enumerate(refs):
                    prefix=f'reference{index}'
                    distance=prefix+'_position_distance_m';angle=prefix+'_orientation_distance_rad'
                    delta=prefix+'_signed_object_deviation_m'
                    metrics.append(dict(train_episode=ref['source_episode_id'],arm=ref['arm'],
                        min_position_distance_right_minus_left_m=float(b[distance][:n].min()-a[distance][:n].min()),
                        mean_position_distance_right_minus_left_m=float(b[distance][:n].mean()-a[distance][:n].mean()),
                        mean_object_deviation_right_minus_left_m=(b[delta][:n]-a[delta][:n]).mean(axis=0).tolist(),
                        min_orientation_distance_right_minus_left_rad=float(b[angle][:n].min()-a[angle][:n].min())))
            pairs.append(dict(source_episode_id=episode,seed=left['seed'],state_ref=left['state_ref'],
                left=left['model'],right=right['model'],common_prefix_ticks=n,metrics=metrics))
    write_report(output/'paired.json',dict(pairs=pairs,semantics='descriptive differences over actual aligned common prefix; not a causal or success score'))
    plot(output,entries,refs)
    write_report(output/'manifest.json',dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.iterdir())]))
    return entries


def plot(output,entries,refs):
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    for episode in sorted({e['source_episode_id'] for e in entries}):
        selected=[e for e in entries if e['source_episode_id']==episode]
        svg=ET.Element('{'+ns+'}svg',width='1200',height=str(100+len(refs)*1000))
        def node(tag,**attrs):return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
        node('rect',width='100%',height='100%',fill='white')
        node('text',x=15,y=25,font_size=16).text=f'{episode}: preliminary train references; no threshold or contact inference'
        arrays=[dict(np.load(output/e['archive'],allow_pickle=False)) for e in selected]
        for index,ref in enumerate(refs):
            fields=[f'reference{index}_position_distance_m',*[f'reference{index}_signed_object_deviation_m']*3,
                f'reference{index}_orientation_distance_rad']
            labels=['position distance (m)', 'object signed dx (m)','object signed dy (m)','object signed dz (m)',
                'SO(3) orientation distance (rad)']
            for ch,(field,label) in enumerate(zip(fields,labels)):
                values=[a[field][:,ch-1] if 1<=ch<=3 else a[field] for a in arrays]
                lo=min(float(v.min()) for v in values);hi=max(float(v.max()) for v in values);span=max(hi-lo,1e-12)
                x,y,w,h=80,100+1000*index+190*ch,1050,120
                node('text',x=x,y=y-10,font_size=12).text=f"train{ref['source_episode_id']} {ref['arm']} frame{ref['frame']}: {label}"
                node('rect',x=x,y=y,width=w,height=h,fill='none',stroke='#ccc')
                xmax=max(e['samples'] for e in selected)
                for e,a,v,color in zip(selected,arrays,values,('#2166ac','#b2182b','#238b45')):
                    node('text',x=x+350*selected.index(e),y=y+h+17,fill=color,font_size=11).text=f"{e['model']} valid {len(v)}/{e['samples']}"
                    points=' '.join(f'{x+t/xmax*w:.2f},{y+h-(value-lo)/span*h:.2f}' for t,value in zip(a['control_tick'],v))
                    node('polyline',points=points,fill='none',stroke=color,stroke_width=.8)
                node('text',x=x,y=y+h+33,font_size=11).text=f'actual control ticks 1..{xmax}; range {lo:.6g}..{hi:.6g}; unequal terminal lengths retained'
        ET.ElementTree(svg).write(output/f'{episode}-reference.svg',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--native',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=export(a.geometry,a.native,a.output)
    print(f'{len(r)} actual historical traces compared with certified train references')
