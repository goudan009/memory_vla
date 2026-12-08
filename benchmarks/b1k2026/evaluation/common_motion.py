"""Task-independent full-task motion capture at the existing native metric step.

No additional simulator/policy step, action mutation, reward or success logic.
Each attempt has an immutable UUID-scoped artifact referenced by the native
terminal metric. Missing samples invalidate the optional artifact only.
"""
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

SCHEMA = "b1k2026-common-motion-v1"


def vector(value):
    # The native metric action and the robot getter may return tensors.
    if hasattr(value, "detach"):
        value=value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value=value.tolist()
    if not isinstance(value,(list,tuple)) or not value:
        raise ValueError("expected one flat native motion vector")
    result=[float(v) for v in value]
    if not all(math.isfinite(v) for v in result):
        raise ValueError("nonfinite native motion sample")
    return result


def runtime_joint_mapping(robot):
    """Use the actual R1Pro runtime DOF order, not action vector order."""
    names=list(robot.joints)
    if names!=list(robot.dof_names_ordered) or len(set(names))!=len(names):
        raise ValueError("runtime DOF order differs from joint dictionary")
    result=[]
    for i,name in enumerate(names):
        joint=robot.joints[name]
        kind=str(joint.joint_type).lower()
        unit="rad" if "revolute" in kind or "continuous" in kind else "m" if "prismatic" in kind else None
        if unit is None:
            raise ValueError("unrecognized runtime joint type: "+kind)
        limited=bool(joint.has_limit)
        lo=float(joint.lower_limit) if limited else None
        hi=float(joint.upper_limit) if limited else None
        if limited and (not math.isfinite(lo) or not math.isfinite(hi) or lo>hi):
            raise ValueError("invalid runtime joint limit")
        result.append(dict(index=i,name=name,type=kind,position_unit=unit,velocity_unit=unit+"/s",
                           has_limit=limited,lower=lo,upper=hi))
    return result


class MotionRecorder:
    def __init__(self, output, instance_id, rollout_id, *, joint_mapping=None):
        self.output=Path(output)
        self.identity=dict(instance_id=int(instance_id),rollout_id=int(rollout_id))
        self.token=uuid4().hex
        self.relative=f"diagnostics/common/{self.token}.jsonl"
        self.path=self.output/self.relative
        self.stream=None
        self.digest=hashlib.sha256()
        self.steps=0
        self.shape=None
        self.error=None
        self.receipt=None
        self.joint_mapping=joint_mapping
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.stream=self.path.open("xb")
            start=dict(event="start",schema=SCHEMA,identity=self.identity)
            if self.joint_mapping is not None:start["joint_mapping"]=self.joint_mapping
            self._write(start)
        except Exception as exc:
            self.abort(exc)

    def _write(self,row):
        data=(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n").encode()
        self.stream.write(data)
        self.digest.update(data)

    def abort(self,error):
        if self.stream is not None:
            try:self.stream.close()
            except OSError:pass
            self.stream=None
        self.error=f"{type(error).__name__}: {error}"
        self.receipt=None

    def record(self,tick,action,positions=None,velocities=None):
        if self.stream is None:return
        try:
            if tick!=self.steps+1:
                raise ValueError("nonconsecutive native control tick")
            a=vector(action)
            q=vector(positions) if positions is not None else None
            dq=vector(velocities) if velocities is not None else None
            if (q is None)!=(dq is None) or (q is not None and len(q)!=len(dq)):
                raise ValueError("joint state shape mismatch")
            shape=(len(a),len(q) if q is not None else None)
            if self.joint_mapping is not None and shape[1]!=len(self.joint_mapping):
                raise ValueError("runtime joint mapping and measured state differ")
            if self.shape is None:self.shape=shape
            if self.shape!=shape:raise ValueError("native motion layout changed")
            self._write(dict(event="step",tick=tick,action=a,joint_positions=q,joint_velocities=dq))
            self.steps=tick
        except Exception as exc:
            self.abort(exc)

    def finish(self,steps):
        if self.receipt is not None:return self.receipt
        if self.stream is None:return None
        try:
            if steps<1 or steps!=self.steps:
                raise ValueError("native terminal step count does not match motion trace")
            self._write(dict(event="stop",steps=steps))
            self.stream.close()
            self.stream=None
            self.receipt=dict(schema=SCHEMA,relative=self.relative,identity=self.identity,
                steps=steps,sha256=self.digest.hexdigest(),
                action_source="native_metric_step_action",
                joint_source="native_robot_getters" if self.shape[1] else None)
            return self.receipt
        except Exception as exc:
            self.abort(exc)
            return None
