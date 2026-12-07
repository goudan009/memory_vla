"""Opt-in diagnostic request/receipt contract shared by simulator and policy.

The metadata travels as a small uint8 array through the existing ndarray
WebSocket transport, but must be stripped before model processing. The
caller must fingerprint the exact wire input and prove that the installed
client preserves the metadata. No model inputs, RNG, TE or success changes.
Historical traces lacking the explicit observation event cannot be promoted.
"""
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

SCHEMA = "b1k2026-decision-binding-v1"
TAG = "__memoryvla_decision_v1__"
MAX_TAG = 16384
HEX = re.compile(r"[0-9a-f]{64}\Z")
NAME = re.compile(r"[A-Za-z0-9_.-]{1,220}\Z")
IDENTITY = ("job_id", "unit_id", "attempt", "attempt_index", "seed",
            "source_episode_id", "checkpoint_sha256", "control_tick")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _hash(value, name):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError("invalid " + name)
    return value


def _array(value):
    # Compare the actual ndarray representation, not re-rendered images.
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    if not isinstance(value, np.ndarray):
        raise ValueError("expected actual ndarray or tensor observation")
    if value.dtype.kind not in "buif" or not np.isfinite(value).all():
        raise ValueError("unsupported or nonfinite observation array")
    return np.ascontiguousarray(value)


def _digest_array(value):
    a = _array(value)
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=_sha(a.tobytes(order="C")))


def _identity(identity):
    if set(identity) != set(IDENTITY):
        raise ValueError("incomplete or unknown decision identity")
    result = dict(identity)
    for key in ("job_id", "unit_id"):
        value = result[key]
        if not isinstance(value,str) or not NAME.fullmatch(value) or value in (".",".."):
            raise ValueError("invalid " + key)
    for key in ("attempt", "attempt_index", "seed", "source_episode_id", "control_tick"):
        value = result[key]
        if type(value) is not int or value < (1 if key.startswith("attempt") else 0):
            raise ValueError("invalid " + key)
    if result["seed"] >= 2**32:
        raise ValueError("invalid seed")
    _hash(result["checkpoint_sha256"], "checkpoint hash")
    return result


def fingerprint(observation):
    """Hash every actual wire field, including names, dtypes and shapes.

    No implicit squeeze, cast, image resizing or exclusion of state fields.
    The opt-in integration must verify matching client/server serialization.
    Strict flat ndarray payload; unsupported input is explicitly unavailable.
    """
    if not isinstance(observation, Mapping) or TAG in observation:
        raise ValueError("expected untagged wire observation")
    if not observation or any(not isinstance(k,str) or not k for k in observation):
        raise ValueError("invalid observation keys")
    fields = {key: _digest_array(observation[key]) for key in sorted(observation)}
    rgb = [key for key in fields if key.endswith("::rgb")]
    prop = [key for key in fields if key.endswith("::proprio")]
    pose = [key for key in fields if key.endswith("::cam_rel_poses")]
    if len(rgb)!=3 or len(prop)!=1 or len(pose)!=1:
        raise ValueError("expected actual three-camera R1Pro wire observation")
    for key in rgb:
        shape = fields[key]["shape"]
        if (len(shape) not in (3,4) or (len(shape)==4 and shape[0]!=1)
                or shape[-1] not in (3,4) or min(shape[-3:-1])<=0
                or fields[key]["dtype"]!="|u1"):
            raise ValueError("invalid native RGB buffer")
    for key,length in ((prop[0],61),(pose[0],21)):
        shape=fields[key]["shape"]
        if shape not in ([length],[1,length]):
            raise ValueError("unexpected native state or camera pose shape")
    return dict(fields=fields, observation_sha256=_sha(_json(fields)))


def make_tag(observation, identity):
    """Return a new observation mapping and its immutable request evidence.

    Do not insert metadata into the model's actual observation mapping.
    This helper constructs a wire mapping only; the caller sends it through
    an explicitly opted-in diagnostic transport.
    """
    identity=_identity(identity)
    sig=fingerprint(observation)
    payload=dict(schema=SCHEMA,identity=identity,**sig)
    payload["request_id"]=_sha(_json(payload))
    encoded=_json(payload)
    if len(encoded)>MAX_TAG:
        raise ValueError("diagnostic tag too large")
    return {**observation,TAG:np.frombuffer(encoded,dtype=np.uint8).copy()},payload


def receive_tag(wire, *, checkpoint_sha256):
    """Strip and independently verify metadata before invoking model."""
    if not isinstance(wire,Mapping) or TAG not in wire:
        raise ValueError("missing explicit diagnostic request tag")
    raw=_array(wire[TAG])
    if raw.dtype!=np.uint8 or raw.ndim!=1 or not 0<raw.size<=MAX_TAG:
        raise ValueError("invalid diagnostic request tag encoding")
    try:
        supplied=json.loads(raw.tobytes().decode("utf-8"))
    except (UnicodeError,ValueError) as exc:
        raise ValueError("invalid diagnostic request tag JSON") from exc
    if not isinstance(supplied,dict) or supplied.get("schema")!=SCHEMA:
        raise ValueError("unknown diagnostic request schema")
    observation={key:value for key,value in wire.items() if key!=TAG}
    _,expected=make_tag(observation,supplied["identity"])
    if supplied!=expected:
        raise ValueError("wire observation or request identity mismatch")
    if expected["identity"]["checkpoint_sha256"]!=_hash(checkpoint_sha256,"serving checkpoint"):
        raise ValueError("diagnostic request targets a different checkpoint")
    return observation,expected


def action_signature(action):
    """Match the verified native client float32 conversion (23 channels)."""
    a=_array(action)
    if a.shape not in ((23,),(1,23)) or a.dtype.kind!="f":
        raise ValueError("expected one actual physical action")
    a=np.ascontiguousarray(a.reshape(23),dtype="<f4")
    if not np.isfinite(a).all():
        raise ValueError("invalid physical action conversion")
    return _digest_array(a)


def make_receipt(request, action, capture_sha256, *, connection_id):
    """Bind the actual returned post-TE action and capture bytes to a request.

    This does not imply the action was executed. That is checked against
    the evaluator's separate pre-observation and post-step events.
    """
    if not isinstance(connection_id,str) or not NAME.fullmatch(connection_id):
        raise ValueError("invalid connection identity")
    if request.get("schema")!=SCHEMA:
        raise ValueError("unknown diagnostic request schema")
    _identity(request["identity"])
    if _sha(_json({k:v for k,v in request.items() if k!="request_id"}))!=request.get("request_id"):
        raise ValueError("request digest mismatch")
    return dict(schema=SCHEMA,request=request,connection_id=connection_id,
                returned_action=action_signature(action),
                capture_sha256=_hash(capture_sha256,"capture hash"))


def validate_execution(receipt, trace_path, terminal, *, job_id, checkpoint_sha256,
                       capture_path):
    """Certify one capture against a valid, finalized native stage attempt.

    The trace must contain the exact request evidence emitted immediately
    before the actual policy.forward call, and the actual model_action and
    next step. Matching actions alone or server-only observations cannot pass.
    """
    if receipt.get("schema")!=SCHEMA:
        raise ValueError("unknown receipt schema")
    request=receipt["request"];identity=_identity(request["identity"])
    if _sha(_json({k:v for k,v in request.items() if k!="request_id"}))!=request.get("request_id"):
        raise ValueError("request digest mismatch")
    if terminal.get("valid") is not True:
        raise ValueError("terminal attempt is not valid")
    expected=dict(job_id=job_id,checkpoint_sha256=checkpoint_sha256,
                  unit_id=terminal.get("unit_id"),attempt=terminal.get("attempt"),
                  attempt_index=terminal.get("attempt_index",1),seed=terminal.get("seed"),
                  source_episode_id=terminal.get("source_episode_id"))
    if any(identity.get(k)!=v for k,v in expected.items()):
        raise ValueError("receipt does not belong to this terminal attempt")
    tick=identity["control_tick"]
    steps=terminal.get("steps")
    if type(steps) is not int or not 0<=tick<steps:
        raise ValueError("diagnostic tick was not executed")
    p=Path(trace_path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>32*1024*1024:
        raise ValueError("invalid native trace path")
    raw=p.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or rows[0].get("event")!="unit_start" or rows[-1].get("event")!="unit_stop" or rows[-1].get("paused") is not False:
        raise ValueError("trace is not a finalized attempt")
    for k in ("unit_id","attempt","seed","checkpoint_sha256"):
        if rows[0].get(k)!=identity[k]:
            raise ValueError("native trace start identity mismatch")
    if any(r.get("event")=="backend_error" for r in rows):
        raise ValueError("trace contains a backend error")
    executed=[r for r in rows if r.get("event")=="step"]
    if [r.get("control_tick") for r in executed]!=list(range(1,steps+1)):
        raise ValueError("trace control tick sequence mismatch")
    def one(event,t):
        matches=[(i,r) for i,r in enumerate(rows) if r.get("event")==event and r.get("control_tick")==t]
        if len(matches)!=1:
            raise ValueError("missing or ambiguous independent "+event+" event")
        return matches[0]
    oi,obs=one("decision_observation",tick)
    ai,action=one("model_action",tick)
    si,step=one("step",tick+1)
    if not oi<ai<si or obs.get("request")!=request:
        raise ValueError("simulator request evidence mismatch")
    if action_signature(np.asarray(action["action"],dtype=np.float32))!=receipt["returned_action"]:
        raise ValueError("model action mismatch")
    if action_signature(np.asarray(step["action"],dtype=np.float32))!=receipt["returned_action"]:
        raise ValueError("executed action mismatch")
    capture=Path(capture_path)
    if capture.is_symlink() or not capture.is_file() or capture.stat().st_size>128*1024*1024:
        raise ValueError("invalid capture file")
    if _sha(capture.read_bytes())!=receipt["capture_sha256"]:
        raise ValueError("capture content mismatch")
    # Require the attention artifact's own identity, not merely a hash
    # copied from an unrelated file. Only NPZ without pickle is accepted.
    with np.load(capture,allow_pickle=False) as archive:
        metadata=json.loads(str(archive["metadata_json"].item()))
    cap=metadata.get("identity",{})
    if metadata.get("schema")!="b1k2026-spatial-diagnostics-v1" or any(
            cap.get(k)!=v for k,v in {
                "checkpoint_sha256":checkpoint_sha256,"unit_id":identity["unit_id"],
                "decision_id":request["request_id"],
                "observation_sha256":request["observation_sha256"]}.items()):
        raise ValueError("capture internal identity mismatch")
    return dict(schema=SCHEMA,identity=identity,request_id=request["request_id"],
                observation_sha256=request["observation_sha256"],
                trace_sha256=_sha(raw),capture_sha256=receipt["capture_sha256"])
