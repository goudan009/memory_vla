"""Diagnostic bridge: decode frame zero in the matching legacy runtime.

This module intentionally does not start Isaac, select a GPU, modify an old
runtime or certify a native snapshot. Call from an authorized legacy replay
worker that has constructed the original scene with the official playback
wrapper. The exported named state is evidence for semantic migration, not a
post2 load_state payload.
"""
import hashlib
import json
import math
from pathlib import Path


def _plain(value):
    if hasattr(value, "detach"):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            # Preserve registry keys without silently collapsing types.
            return {"__entries__": [[_plain(k), _plain(v)] for k,v in value.items()]}
        return {k:_plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [_plain(v) for v in value]
    if type(value) is float and not math.isfinite(value):
        raise ValueError("nonfinite legacy state")
    if value is None or type(value) in (str,int,float,bool):
        return value
    if hasattr(value,"tolist"):
        return _plain(value.tolist())
    raise ValueError("unsupported legacy state type: "+type(value).__name__)


def named_joint_state(entity):
    """Use articulation DOF indices, not dict order or a float-vector offset."""
    q=_plain(entity.get_joint_positions(normalized=False))
    qd=_plain(entity.get_joint_velocities(normalized=False))
    if len(q)!=len(qd) or not q:
        raise ValueError("invalid articulated state")
    out={}
    covered=set()
    for name,joint in entity.joints.items():
        if not joint.n_dof:
            continue
        indices=[int(i) for i in joint.dof_indices]
        if len(indices)!=joint.n_dof or any(i<0 or i>=len(q) or i in covered for i in indices) or len(set(indices))!=len(indices):
            raise ValueError("invalid named DOF mapping: "+name)
        covered.update(indices)
        out[name]={"position":[q[i] for i in indices],"velocity":[qd[i] for i in indices]}
    if covered!=set(range(len(q))):
        raise ValueError("named DOF mapping does not cover articulation")
    return out


def decode_initial(sim,group):
    """Official matching legacy deserializer must consume the complete state."""
    import torch
    if len(group["state"])!=len(group["action"])+1 or len(group["state_size"])!=len(group["state"]):
        raise ValueError("unexpected original frame convention")
    size=int(group["state_size"][0])
    if not 0<size<=group["state"].shape[1]:
        raise ValueError("invalid frame-zero serialized size")
    source=torch.as_tensor(group["state"][0,:size]).detach().cpu().contiguous()
    if not torch.isfinite(source).all():
        raise ValueError("nonfinite serialized initial state")
    decoded,used=sim.deserialize(source)
    if int(used)!=size:
        raise ValueError("legacy deserializer did not consume full frame zero")
    return decoded,dict(serialized_size=size,consumed=int(used),
        serialized_sha256=hashlib.sha256(source.numpy().tobytes()).hexdigest())


def export_initial(sim,group,robot,*,identity,output):
    """Save full named decoded state and legacy robot readback, no propagation.

    Caller owns the matching legacy scene and has initialized required systems.
    Never call the legacy deserializer against post2. Do not reuse the resulting
    JSON directly with post2 load_state.
    """
    decoded,proof=decode_initial(sim,group)
    # Read the actual legacy physical state after a same-version load. No
    # simulation tick: the recorded initial state must not be advanced.
    sim.load_state(decoded,serialized=False)
    position,quaternion=robot.get_position_orientation()
    result=dict(protocol="legacy-frame-zero-evidence-v1",identity=identity,
        source=proof,decoded_named_state=_plain(decoded),
        robot=dict(name=robot.name,joints=named_joint_state(robot),
            position=_plain(position),quaternion=_plain(quaternion)),
        execution_verified=False,physical_equivalence_verified=False)
    with Path(output).open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    return result


def joint_target(entity,source):
    """Construct complete target q/qd by joint name and local DOF index.

    Does not infer aliases, reorder within multidof joints or silently drop
    missing joints. Different articulation schemas require an explicit audit.
    """
    target=named_joint_state(entity)
    if set(source)!=set(target):
        raise ValueError("source/target joint names differ; explicit mapping required")
    q=[None]*sum(len(v["position"]) for v in target.values())
    qd=[None]*len(q)
    for name,joint in entity.joints.items():
        if not joint.n_dof:
            continue
        row=source[name]
        if set(row)!={"position","velocity"} or len(row["position"])!=joint.n_dof or len(row["velocity"])!=joint.n_dof:
            raise ValueError("joint dimension mismatch: "+name)
        for local,index in enumerate(joint.dof_indices):
            p,v=row["position"][local],row["velocity"][local]
            if type(p) not in (int,float) or type(v) not in (int,float) or not math.isfinite(p) or not math.isfinite(v):
                raise ValueError("invalid joint value: "+name)
            q[index],qd[index]=p,v
    if None in q or None in qd:
        raise ValueError("incomplete target DOF mapping")
    return q,qd


def apply_robot_joint_candidate(robot,evidence):
    """Engineering-only candidate for isolating the frame-zero robot mismatch.

    Does NOT restore root/world pose, other objects, drives/controller state,
    assisted grasp or particles. Cannot grant any execution capability.
    """
    import torch
    if evidence.get("protocol")!="legacy-frame-zero-evidence-v1" or evidence["robot"]["name"]!=robot.name:
        raise ValueError("legacy robot identity mismatch")
    before=named_joint_state(robot)
    q,qd=joint_target(robot,evidence["robot"]["joints"])
    actual=robot.get_joint_positions(normalized=False)
    robot.set_joint_positions(torch.as_tensor(q,dtype=actual.dtype,device=actual.device),
                              normalized=False,drive=False)
    robot.set_joint_velocities(torch.as_tensor(qd,dtype=actual.dtype,device=actual.device),
                               normalized=False,drive=False)
    after=named_joint_state(robot)
    source=evidence["robot"]["joints"]
    errors={n:{k:max(abs(x-y) for x,y in zip(source[n][k],after[n][k]))
               for k in ("position","velocity")} for n in source}
    return dict(before=before,after=after,max_abs_error_by_joint=errors,
        execution_verified=False,physical_equivalence_verified=False)
