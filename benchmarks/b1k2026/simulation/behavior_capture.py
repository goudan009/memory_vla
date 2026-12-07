"""Isolated read-only behavior instrumentation; no policy or upstream mutation.

Frames are defined by actual opposing inner COLLISION support features, not
EEF origins. Curved collision meshes can have a point rather than a flat face.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ASSETS = Path('/nvme3/datasets/b1k2026-assets/data/omnigibson-robot-assets/models/r1pro')


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    a = np.asarray(value, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite physical readback')
    return a


def inner_face_center(points, axis, side):
    """Centroid of an actual flat collision support face, no invented offset."""
    points = array(points)
    axis = array(axis)
    if points.ndim != 2 or points.shape[1] != 3 or axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError('invalid collision points/closing axis')
    projection = points @ axis
    extreme = projection.max() if side == 'max' else projection.min()
    # Numerical coplanarity only; not a grasp success/distance threshold.
    face = np.unique(points[np.abs(projection - extreme) < 1e-6], axis=0)
    if len(face) < 3 or np.linalg.matrix_rank(face - face.mean(axis=0), tol=1e-7) < 2:
        raise ValueError('no measured planar inner collision face')
    # BBox center on the measured planar support face avoids mesh tessellation bias.
    return (face.min(axis=0) + face.max(axis=0)) / 2, len(face)


def inner_support_center(points, axis, side):
    """Center of the exact directional support feature (point/edge/face).

    This is a geometric definition, not a contact point, grasp-success
    threshold, or factory TCP. No planar pad is assumed on the real mesh.
    """
    points=array(points);axis=array(axis)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or
            axis.shape!=(3,) or not np.isclose(np.linalg.norm(axis),1) or side not in ('min','max')):
        raise ValueError('invalid collision support geometry')
    projection=points@axis
    extreme=projection.min() if side=='min' else projection.max()
    feature=np.unique(points[np.abs(projection-extreme)<1e-6],axis=0)
    return (feature.min(0)+feature.max(0))/2,len(feature)


@lru_cache(maxsize=1)
def asset_identity():
    files = [ASSETS/'urdf/r1pro.urdf', ASSETS/'usd/r1pro.usda', ASSETS/'r1pro.yaml']
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def measure(env, robot):
    from omnigibson.utils.usd_utils import RigidContactAPI
    from benchmarks.b1k2026.evaluation.behavior_diagnostics import rotation
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    bag = env.scene.object_registry('name', OBJECTS['bag'])
    names = list(robot.joints)
    if names!=list(robot.dof_names_ordered):
        raise ValueError('runtime joint dictionary differs from actual DOF ordering')
    q = array(robot.get_joint_positions())
    if q.shape != (len(names),):
        raise ValueError('physical joint order not one DOF per runtime joint')
    joint_map = []
    for i, (name, joint) in enumerate(robot.joints.items()):
        joint_map.append(dict(index=i, name=name, lower=float(joint.lower_limit),
            upper=float(joint.upper_limit), type=str(joint.joint_type),
            has_limit=bool(joint.has_limit),
            source='runtime JointPrim; +/-1000 may mean unbounded, not physical limit'))
    result = dict(joint_mapping=joint_map, grasp_frames={}, physical_contacts={}, gaps=[])
    urdf = ET.parse(ASSETS/'urdf/r1pro.urdf').getroot()
    for arm in robot.arm_names:
        fingers = robot.finger_links[arm]
        try:
            if len(fingers) != 2:
                raise ValueError('not parallel jaw')
            parents = []
            for name in robot.finger_joint_names[arm]:
                j = urdf.find(f"joint[@name='{name}']")
                if j is None or j.attrib['type'] != 'prismatic':
                    raise ValueError('actual URDF finger joint missing')
                if not np.allclose([float(x) for x in j.find('origin').attrib.get('rpy','0 0 0').split()],0):
                    raise ValueError('nonidentity finger joint rotation needs explicit transform')
                parents.append(j.find('parent').attrib['link'])
                runtime = robot.joints[name]
                if (runtime.body1 != robot.links[j.find('child').attrib['link']].prim_path or
                        runtime.body0 != robot.links[j.find('parent').attrib['link']].prim_path):
                    raise ValueError('URDF/runtime child mismatch')
            if len(set(parents)) != 1:
                raise ValueError('fingers have different parent')
            parent = robot.links[parents[0]]
            p, quat = parent.get_position_orientation(); p=array(p); quat=array(quat)
            rot=rotation(quat)
            clouds=[(array(f.collision_boundary_points_world)-p) @ rot for f in fingers]
            axes=[array([float(x) for x in urdf.find(f"joint[@name='{name}']/axis").attrib['xyz'].split()])
                  for name in robot.finger_joint_names[arm]]
            if not np.allclose(axes[0],-axes[1]):
                raise ValueError('nonopposing measured URDF axes')
            axis=axes[0]/np.linalg.norm(axes[0])
            order=np.argsort([c.mean(axis=0)@axis for c in clouds])
            low,nlow=inner_support_center(clouds[order[0]],axis,'max')
            high,nhigh=inner_support_center(clouds[order[1]],axis,'min')
            center=(low+high)/2
            definition=dict(parent_link=parents[0],finger_links=[f.name for f in fingers],
                closing_axis_parent=axis.tolist(),
                origin='midpoint of opposing directional collision support-feature bounding-box centers; point/edge/face allowed',
                orientation='actual common parent gripper quaternion; no symmetry assumed',
                assets=asset_identity())
            frame_id='r1pro-inner-collision-support-center:'+hashlib.sha256(json.dumps(definition,sort_keys=True).encode()).hexdigest()
            result['grasp_frames'][arm]=dict(frame_id=frame_id,position=(p+rot@center).tolist(),
                quaternion=quat.tolist(),definition=definition,inner_face_vertices=[nlow,nhigh],
                measured_inner_centers_parent=[low.tolist(),high.tolist()],
                signed_support_gap_m=float((high-low)@axis),
                finger_prim_paths=[str(f.prim_path) for f in fingers],
                interpretation='measured geometric grasp center; not measured contact point or a factory-certified TCP')
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            result['grasp_frames'][arm]=None
            result['gaps'].append(f'{arm} grasp frame: {exc}')
        # Read actual contact reporting availability first: empty API coverage is
        # UNKNOWN, never zero contacts. Pair orientation can be either direction.
        per_finger=[]; scene_idx=env.scene.idx
        for finger in fingers:
            fp=str(finger.prim_path); targets=set(bag.links.values())
            try:
                nrow=int(RigidContactAPI.get_contact_row_indices(scene_idx,{finger}).numel())
                ncol=int(RigidContactAPI.get_contact_col_indices(scene_idx,targets).numel())
                reverse_row=int(RigidContactAPI.get_contact_row_indices(scene_idx,targets).numel())
                reverse_col=int(RigidContactAPI.get_contact_col_indices(scene_idx,{finger}).numel())
                if not (nrow and ncol or reverse_row and reverse_col):
                    per_finger.append(dict(finger_prim_path=fp,known=False,pairs=None));continue
                pairs=set()
                if nrow and ncol:
                    pairs |= RigidContactAPI.get_contact_pairs(scene_idx,{finger},targets,current_only=True)
                if reverse_row and reverse_col:
                    pairs |= RigidContactAPI.get_contact_pairs(scene_idx,targets,{finger},current_only=True)
                per_finger.append(dict(finger_prim_path=fp,known=True,pairs=[list(p) for p in sorted(pairs)]))
            except (ValueError,KeyError,AttributeError,RuntimeError) as exc:
                per_finger.append(dict(finger_prim_path=fp,known=False,pairs=None,error=str(exc)))
        known=all(f['known'] for f in per_finger)
        result['physical_contacts'][arm]=dict(fingers=per_finger,
            both_fingers_touching_bag=all(bool(f['pairs']) for f in per_finger) if known else None,
            source='RigidContactAPI.get_contact_pairs(current_only=True), last physics substep; not assisted held')
    return result
