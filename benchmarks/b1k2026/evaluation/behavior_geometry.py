"""CPU reconstruction of measured gripper geometry; no simulation or contacts.

Calibration uses train collision geometry only. Historical EEF observations are
independent checks of the kinematic mapping, never substituted for the center.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .behavior_batch import SOURCES, bind_terminal, read, sha
from .behavior_diagnostics import relative_pose, write_report


class MeasuredGeometry:
    def __init__(self, report_path):
        self.path = Path(report_path)
        report = read(self.path)
        if not report['passed'] or report['source']['split'] != 'train':
            raise ValueError('need actual completed train geometry readback')
        self.report = report
        for path, digest in report['assets'].items():
            if sha(path) != digest:
                raise ValueError('measured robot asset changed')
        urdf = next(p for p in report['assets'] if p.endswith('.urdf'))
        root = ET.parse(urdf).getroot()
        self.joints = {j.attrib['name']: j for j in root.findall('joint')}
        self.parents = {j.find('child').attrib['link']: j for j in root.findall('joint')}
        first = report['samples'][0]['physical_state']
        self.names = [j['name'] for j in first['joint_mapping']]
        if any(row['physical_state']['joint_mapping'] != first['joint_mapping'] for row in report['samples']):
            raise ValueError('actual native joint mapping changed')
        self.q0 = dict(zip(self.names, first['joint_positions']))
        self.geometry = first['grasp_frames']
        # EEF helper links are USD-only; read their real fixed-joint transforms.
        # They validate historical FK but never define the measured grasp center.
        from pxr import Usd, UsdPhysics
        usd = next(p for p in report['assets'] if p.endswith('.usda'))
        stage = Usd.Stage.Open(usd)
        self.eef_offsets = {}
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.FixedJoint):
                continue
            joint = UsdPhysics.FixedJoint(prim)
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            for arm in self.geometry:
                if ([p.name for p in body0] != [arm+'_gripper_link'] or
                        [p.name for p in body1] != [arm+'_eef_link']):
                    continue
                def local(pos, quat):
                    transform = np.eye(4)
                    q = quat.Get()
                    transform[:3, :3] = Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
                    transform[:3, 3] = pos.Get()
                    return transform
                self.eef_offsets[arm] = (local(joint.GetLocalPos0Attr(),joint.GetLocalRot0Attr()) @
                    np.linalg.inv(local(joint.GetLocalPos1Attr(),joint.GetLocalRot1Attr())))
        if set(self.eef_offsets) != set(self.geometry):
            raise ValueError('actual USD EEF helper binding absent')

    @staticmethod
    def vector(node, key, default='0 0 0'):
        return np.asarray([float(x) for x in node.attrib.get(key, default).split()])

    def transform(self, state, link):
        q = np.asarray(state['joint_positions'])
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError('missing actual joint positions')
        values = dict(zip(self.names, q))
        chain = []
        while link != 'base_link':
            joint = self.parents[link]
            chain.append(joint)
            link = joint.find('parent').attrib['link']
        pose = state['robot_pose']
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(pose['quaternion']).as_matrix()
        transform[:3, 3] = pose['position']
        for joint in reversed(chain):
            origin = joint.find('origin')
            local = np.eye(4)
            if origin is not None:
                local[:3, 3] = self.vector(origin, 'xyz')
                local[:3, :3] = Rotation.from_euler('xyz', self.vector(origin, 'rpy')).as_matrix()
            motion = np.eye(4)
            kind = joint.attrib['type']
            if kind != 'fixed':
                axis = self.vector(joint.find('axis'), 'xyz')
                value = values[joint.attrib['name']]
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * value
                else:
                    raise ValueError('unsupported actual URDF joint '+kind)
            transform = transform @ local @ motion
        return transform

    def frame(self, state, arm):
        measured = self.geometry[arm]
        center = np.mean(measured['measured_inner_centers_parent'], axis=0)
        values = dict(zip(self.names, state['joint_positions']))
        for suffix in ('1', '2'):
            name = f'{arm}_gripper_finger_joint{suffix}'
            joint = self.joints[name]
            if joint.attrib['type'] != 'prismatic':
                raise ValueError('calibrated finger is no longer prismatic')
            center += self.vector(joint.find('axis'), 'xyz') * (values[name]-self.q0[name])/2
        parent = self.transform(state, measured['definition']['parent_link'])
        return dict(position=(parent[:3, 3]+parent[:3, :3] @ center).tolist(),
            quaternion=Rotation.from_matrix(parent[:3, :3]).as_quat().tolist(),
            frame_id=measured['frame_id'], provenance='URDF + train-native measured collision geometry reconstruction')

    def validate(self):
        result = {}
        for arm in self.geometry:
            position, angle = [], []
            for row in self.report['samples']:
                state = row['physical_state']
                actual = state['grasp_frames'][arm]
                predicted = self.frame(state, arm)
                position.append(np.linalg.norm(np.asarray(actual['position'])-predicted['position']))
                angle.append((Rotation.from_quat(actual['quaternion']).inv() *
                    Rotation.from_quat(predicted['quaternion'])).magnitude())
            result[arm] = dict(samples=len(position), position_error_max_m=max(position),
                position_error_rms_m=float(np.sqrt(np.mean(np.square(position)))),
                angle_error_max_rad=max(angle), frame_id=self.geometry[arm]['frame_id'])
        return result


def export(root, history, calibration, output, sources=(8187,8182,8188)):
    root, history, output = Path(root), Path(history), Path(output)
    geometry = MeasuredGeometry(calibration)
    validation = geometry.validate()
    # Numerical reconstruction check, not a scientific grasp/contact threshold.
    if any(r['position_error_max_m'] > 1e-5 or r['angle_error_max_rad'] > 1e-5 for r in validation.values()):
        raise ValueError('reconstruction differs from actual native geometry')
    topology = read(history.parent/'joint-topology-evidence.json')
    if topology['joint_names'] != geometry.names:
        raise ValueError('independent runtime topology differs')
    receipt = root/topology['verified_receipt']
    if sha(receipt) != topology['receipt_sha256']:
        raise ValueError('independent topology receipt changed')
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for model in read(history/'manifest.json')['models']:
        for episode in sources:
            original = history/f'{model}-{episode}.json'
            report = read(original)
            trace = root/report['trace_path']
            if sha(trace) != report['trace_sha256']:
                raise ValueError('historical trace changed')
            bound = bind_terminal(trace, root/report['terminal_path'], report['checkpoint_sha256'])
            if bound['terminal_sha256'] != report['terminal_sha256']:
                raise ValueError('terminal changed')
            rows = [json.loads(line) for line in trace.open() if line.strip()]
            steps = [r for r in rows if r['event'] == 'step']
            numeric = dict(control_tick=np.asarray([r['control_tick'] for r in steps]))
            summaries = {}
            for arm in geometry.geometry:
                poses, errors = [], []
                for row in steps:
                    state = row['physical_state']
                    # Each real historical EEF observation independently tests
                    # joint order, base transform, and URDF chain at that tick.
                    eef = (geometry.transform(state, arm+'_gripper_link') @ geometry.eef_offsets[arm])[:3, 3]
                    observed = row.get('grasp_kinematics', {}).get('arms', {}).get(arm, {}).get('eef_world_m')
                    if observed is None:
                        raise ValueError('no independent EEF validation for historical mapping')
                    errors.append(float(np.linalg.norm(eef-observed)))
                    poses.append(relative_pose(state['object_poses']['bag'], geometry.frame(state, arm)))
                if max(errors) > 1e-5:
                    raise ValueError('historical kinematic mapping not verified')
                xyz = np.asarray([p[0] for p in poses])
                rot = np.asarray([p[1] for p in poses])
                distance = np.linalg.norm(xyz, axis=1)
                numeric.update({arm+'_object_from_grasp_xyz_m': xyz,
                    arm+'_object_from_grasp_rotation': rot,
                    arm+'_distance_to_bag_origin_m': distance,
                    arm+'_eef_validation_error_m': np.asarray(errors)})
                nearest = int(np.argmin(distance))
                summaries[arm] = dict(geometry_valid=len(poses), geometry_total=len(steps),
                    min_distance_to_bag_origin_m=float(distance[nearest]),
                    nearest_control_tick=int(steps[nearest]['control_tick']),
                    nearest_object_from_grasp_xyz_m=xyz[nearest].tolist(),
                    eef_position_check_max_error_m=max(errors),
                    success_reference_distance=None, physical_contact_rate=None, runtime_limit_rate=None)
            target = output/f'{model}-{episode}.npz'
            np.savez_compressed(target, **numeric)
            with np.load(target, allow_pickle=False) as check:
                for key, value in numeric.items():
                    np.testing.assert_equal(check[key], value)
            entries.append(dict(model=model, source_episode_id=episode, seed=report['seed'],
                checkpoint_sha256=report['checkpoint_sha256'], trace_sha256=sha(trace),
                terminal_sha256=bound['terminal_sha256'], valid=bound['record']['valid'],
                state_ref=report['state_ref'], samples=len(steps), arms=summaries,
                archive=target.name, archive_sha256=sha(target)))
    with (output/'per-state.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model','source_episode_id','seed','arm','valid','geometry_valid','geometry_total',
            'min_distance_to_bag_origin_m','nearest_tick','object_x_m','object_y_m','object_z_m','eef_check_max_error_m'])
        for e in entries:
            for arm, r in e['arms'].items():
                writer.writerow([e['model'],e['source_episode_id'],e['seed'],arm,e['valid'],r['geometry_valid'],
                    r['geometry_total'],r['min_distance_to_bag_origin_m'],r['nearest_control_tick'],
                    *r['nearest_object_from_grasp_xyz_m'],r['eef_position_check_max_error_m']])
    result = dict(schema='behavior-reconstructed-geometry-v1', entries=entries, validation=validation,
        calibration_report=str(calibration),calibration_sha256=sha(calibration),assets=geometry.report['assets'],
        independent_topology_receipt=str(receipt), independent_topology_receipt_sha256=sha(receipt),
        semantics='reconstructed collision-support center and parent orientation; NOT factory TCP, contact point or successful-grasp target',
        reference=None, scales=None, thresholds=None,
        gap='historical physical contact pairs and per-tick runtime limits unavailable; successful train reference not yet certified')
    write_report(output/'summary.json',result)
    write_report(output/'manifest.json',dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.iterdir())]))
    return result


def supplement(output):
    """Plot observed-length curves and compare only aligned common prefixes."""
    from itertools import combinations
    output = Path(output)
    result = read(output/'summary.json')
    pairs = []
    colors = ('#2166ac','#b2182b','#238b45')
    for episode in sorted({e['source_episode_id'] for e in result['entries']}):
        entries = [e for e in result['entries'] if e['source_episode_id']==episode]
        if len({(e['seed'],e['state_ref']) for e in entries}) != 1:
            raise ValueError('paired state/seed differs')
        arrays = {e['model']:dict(np.load(output/e['archive'],allow_pickle=False)) for e in entries}
        target = output/f'{episode}-geometry.svg'
        if target.exists():
            raise FileExistsError(str(target))
        ns = 'http://www.w3.org/2000/svg'
        ET.register_namespace('',ns)
        svg = ET.Element('{'+ns+'}svg',width='1400',height='2820')
        def node(tag,**attrs):
            return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
        node('rect',width='100%',height='100%',fill='white')
        node('text',x=15,y=25,font_size=16).text=f'{episode}: reconstructed collision-support center; no contact/reference thresholds'
        for i,(e,color) in enumerate(zip(entries,colors)):
            node('text',x=15+i*440,y=52,fill=color,font_size=14).text=f"{e['model']} valid {e['samples']}/{e['samples']} post-step ticks"
        for col,arm in enumerate(('left','right')):
            for e,color in zip(entries,colors):
                a = arrays[e['model']]
                ticks = a['control_tick']
                values = [a[arm+'_distance_to_bag_origin_m'], *a[arm+'_object_from_grasp_xyz_m'].T,
                    *a[arm+'_object_from_grasp_rotation'].reshape(-1,9).T]
                labels = ['distance to bag origin (m); not contact distance',
                    'object-frame x (m)','object-frame y (m)','object-frame z (m)',
                    *[f'object-from-grasp rotation R{i}{j}' for i in range(3) for j in range(3)]]
                for row,(v,label) in enumerate(zip(values,labels)):
                    key = (['distance_to_bag_origin_m']+['object_from_grasp_xyz_m']*3+
                        ['object_from_grasp_rotation']*9)[row]
                    field = arm+'_'+key
                    channel = None if row==0 else row-1 if row<4 else row-4
                    all_v = [a[field] if channel is None else a[field].reshape(len(a[field]),-1)[:,channel]
                        for a in arrays.values()]
                    lo = min(float(a.min()) for a in all_v)
                    hi = max(float(a.max()) for a in all_v)
                    span = max(hi-lo,1e-12)
                    xmax = max(e['samples'] for e in entries)
                    x,y,w,h = 60+col*700,100+row*205,600,140
                    if e is entries[0]:
                        node('text',x=x,y=y-12,font_size=12).text=arm+': '+label
                        node('rect',x=x,y=y,width=w,height=h,fill='none',stroke='#ccc')
                        node('text',x=x,y=y+h+18,font_size=11).text=f'actual 30Hz ticks 1..{xmax}; range {lo:.6g}..{hi:.6g}'
                    points=' '.join(f'{x+t/xmax*w:.2f},{y+h-(value-lo)/span*h:.2f}' for t,value in zip(ticks,v))
                    node('polyline',points=points,fill='none',stroke=color,stroke_width=.8)
        ET.ElementTree(svg).write(target,encoding='utf-8',xml_declaration=True)
        for left,right in combinations(entries,2):
            a,b = arrays[left['model']],arrays[right['model']]
            n = min(left['samples'],right['samples'])
            np.testing.assert_array_equal(a['control_tick'][:n],b['control_tick'][:n])
            arms = {}
            for arm in ('left','right'):
                key = arm+'_distance_to_bag_origin_m'
                xyz = arm+'_object_from_grasp_xyz_m'
                arms[arm] = dict(common_prefix_min_bag_origin_distance_right_minus_left_m=
                    float(b[key][:n].min()-a[key][:n].min()),
                    common_prefix_mean_object_xyz_right_minus_left_m=
                    (b[xyz][:n]-a[xyz][:n]).mean(axis=0).tolist())
            pairs.append(dict(source_episode_id=episode,left=left['model'],right=right['model'],
                seed=left['seed'],state_ref=left['state_ref'],common_prefix_ticks=n,arms=arms,
                note='descriptive same-start observed trajectories; no successful-reference or causal inference'))
    write_report(output/'paired.json',dict(pairs=pairs))
    write_report(output/'supplement-manifest.json',dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(output.iterdir()) if p.name!='supplement-manifest.json']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('root','history','calibration','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--all-ten',action='store_true')
    a = p.parse_args()
    r = export(a.root,a.history,a.calibration,a.output,SOURCES if a.all_ten else (8187,8182,8188))
    supplement(a.output)
    print(json.dumps(dict(entries=len(r['entries']),validation=r['validation'])))
