"""Client-side request journal, automatic bounded retrieval and terminal binding.

Each environment and episode owns a unique journal. Captures are accepted
only for the exact checkpoint, wire observation and actually applied action.
No remote shell/path supplied by a browser; the existing verified inference
SSH identity is used after the evaluator has finalized its native results.
"""
import json
import hashlib
from pathlib import Path
import subprocess
import uuid

import numpy as np
from . import native_diagnostics as nd
from .decision_binding import action_signature

MAX_JOURNAL=4*1024*1024
MAX_TRACE=32*1024*1024
MAX_PUBLISHED=16*1024*1024
MAX_FETCH=32

MAX_REPLAY_BYTES=4*1024*1024
MAX_REPLAY_RAW=16*1024*1024
MAX_REPLAY_EPISODE=64*1024*1024


def _save_replay(output, request, incoming, remaining):
    """Persist exact sampled wire arrays, not reconstructed RGB or new render.
    No policy state or noise is implied by this observation-only snapshot.
    """
    from .decision_binding import _array, fingerprint
    fields={key:_array(value) for key,value in incoming.items()}
    if sum(a.nbytes for a in fields.values())>MAX_REPLAY_RAW or remaining<=0:
        raise ValueError("raw replay budget exceeded")
    if fingerprint(fields)!={k:request[k] for k in ("fields","observation_sha256")}:
        raise ValueError("raw replay fingerprint differs")
    rel=Path("diagnostics/native_observations")/(request["request_id"]+".npz")
    path=Path(output)/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".pending-"+uuid.uuid4().hex)
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream,**fields)
        size=temp.stat().st_size
        if size>min(remaining,MAX_REPLAY_BYTES):
            raise ValueError("compressed replay budget exceeded")
        sha=_sha(temp,MAX_REPLAY_BYTES)
        import os
        os.link(temp,path)
        return dict(relative=rel.as_posix(),sha256=sha,bytes=size,
                    observation_sha256=request["observation_sha256"])
    finally:
        temp.unlink(missing_ok=True)


def _verified_replay(output, request, receipt):
    if not isinstance(receipt,dict):
        return None
    rel=Path("diagnostics/native_observations")/(request["request_id"]+".npz")
    if receipt.get("relative")!=rel.as_posix() or receipt.get("observation_sha256")!=request["observation_sha256"]:
        return None
    try:
        raw=_read(Path(output)/rel,MAX_REPLAY_BYTES)
        if len(raw)!=receipt.get("bytes") or nd.sha(raw)!=receipt.get("sha256"):
            return None
    except (OSError,ValueError):
        return None
    return dict(receipt,status="exact_wire_observation_only")


def _read(path,limit):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>limit:
        raise ValueError("missing or oversized native diagnostic evidence")
    return path.read_bytes()


def _sha(path,limit=MAX_TRACE):
    return nd.sha(_read(path,limit))


def _scope(output):
    return Path(output).name if Path(output).name.startswith("env") and Path(output).name[3:].isdigit() else "single"


class Journal:
    def __init__(self,output,job_id,episode,attempt,checkpoint,configuration):
        self.output=Path(output)
        self.configuration=nd.config(configuration)
        if not self.configuration:raise ValueError("diagnostics not selected")
        self.identity=dict(job_id=nd.safe_name(job_id),scope=_scope(output),episode=nd.safe_name(episode),
                           attempt=attempt,nonce=uuid.uuid4().hex,checkpoint_sha256=checkpoint,**self.configuration)
        nd.check_identity(dict(self.identity,tick=0))
        self.relative=Path("diagnostics/native_requests")/(self.identity["nonce"]+".jsonl")
        self.path=self.output/self.relative
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open("xb")
        self.digest=hashlib.sha256()
        self.seen=set()
        self.mask_capture=None
        self.replay_bytes=0
        self._write(dict(event="start",schema=nd.SCHEMA,identity=self.identity))

    def _write(self,row):
        raw=nd.encode(row)+b"\n"
        self.stream.write(raw);self.stream.flush();self.digest.update(raw)

    def forward(self,policy,original,tick,*args,**kwargs):
        if (self.stream is None or type(tick) is not int or tick<0 or tick in self.seen
            or tick%self.configuration["stride"] or tick//self.configuration["stride"]>=self.configuration["max_samples"]):
            return original(*args,**kwargs)
        client=getattr(policy,"policy",None)
        if (client is None or getattr(client,"_action_chunk_size",None)!=0
                or getattr(client,"_allow_reconnect",True)
                or getattr(client,"_chunk_requests_supported",True)
                or getattr(client,"_action_chunk",None) is not None):
            return original(*args,**kwargs)
        packer=getattr(client,"_packer",None)
        if packer is None:return original(*args,**kwargs)
        self.seen.add(tick)
        request=None
        owner=self
        class Packer:
            def pack(self,incoming):
                nonlocal request
                if request is not None:return packer.pack(incoming)
                try:
                    wire,evidence=nd.make_request(incoming,dict(owner.identity,tick=tick))
                    packed=packer.pack(wire)
                    # The exact pack boundary has accepted the tagged ndarray.
                    row=dict(event="request",request=evidence)
                    try:
                        replay=_save_replay(owner.output,evidence,incoming,MAX_REPLAY_EPISODE-owner.replay_bytes)
                        row["raw_observation"]=replay
                        owner.replay_bytes+=replay["bytes"]
                    except Exception as error:
                        row["raw_observation_error"]=type(error).__name__+":"+str(error)[:120]
                    if owner.mask_capture is not None:
                        try:row["target_masks"]=owner.mask_capture(evidence)
                        except Exception as error:
                            row["target_mask_error"]=type(error).__name__
                            row["target_mask_error_detail"]=str(error)[:300]
                    owner._write(row)
                    request=evidence
                    return packed
                except Exception:
                    # Only serialization/observer failure, before a network
                    # send. Never repeat a model action or a simulation step.
                    return packer.pack(incoming)
            def __getattr__(self,name):return getattr(packer,name)
        client._packer=Packer()
        try:
            result=original(*args,**kwargs)
        finally:
            client._packer=packer
        if request is not None:
            try:self._write(dict(event="returned",request_id=request["request_id"],
                                action=action_signature(result)))
            except Exception:pass
        return result

    def finish(self):
        if self.stream is not None:
            self._write(dict(event="stop"));self.stream.close();self.stream=None
        return dict(schema=nd.SCHEMA,relative=self.relative.as_posix(),
                    sha256=self.digest.hexdigest(),identity=self.identity)


def _journal(output,receipt,expected, *, unique_ticks=False):
    if not isinstance(receipt,dict) or receipt.get("schema")!=nd.SCHEMA:return []
    identity=receipt.get("identity") or {}
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError("journal identity mismatch")
    nd.check_identity(dict(identity,tick=0))
    rel=Path("diagnostics/native_requests")/(identity["nonce"]+".jsonl")
    if receipt.get("relative")!=rel.as_posix():raise ValueError("journal path mismatch")
    raw=_read(Path(output)/rel,MAX_JOURNAL)
    if nd.sha(raw)!=receipt.get("sha256"):raise ValueError("journal hash mismatch")
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or rows[0]!=dict(event="start",schema=nd.SCHEMA,identity=identity) or rows[-1]!={"event":"stop"}:
        raise ValueError("journal not finalized")
    requests={};returned={};masks={};aux={};ticks=set()
    for row in rows[1:-1]:
        if row.get("event")=="request":
            request=row["request"];rid=request["request_id"]
            nd.relative(request)
            if (rid in requests or any(request["identity"].get(k)!=v for k,v in identity.items())):
                raise ValueError("ambiguous request")
            tick=request["identity"]["tick"]
            if unique_ticks and tick in ticks:raise ValueError("ambiguous request control tick")
            ticks.add(tick)
            requests[rid]=request
            if isinstance(row.get("target_masks"),dict):masks[rid]=row["target_masks"]
            aux[rid]=dict(raw_observation=_verified_replay(output,request,row.get("raw_observation")),
                raw_observation_error=row.get("raw_observation_error"),
                target_mask_error=row.get("target_mask_error_detail") or row.get("target_mask_error"))
        elif row.get("event")=="returned":
            rid=row["request_id"]
            if rid not in requests or rid in returned:raise ValueError("ambiguous response")
            returned[rid]=row["action"]
        else:raise ValueError("unknown journal event")
    if len(requests)>identity["max_samples"]:raise ValueError("journal sample budget exceeded")
    return [(r,returned[rid],dict(aux.get(rid,{}),target_masks=masks.get(rid))) for rid,r in requests.items() if rid in returned]


def _stage_units(output,job,plan):
    from .stage_artifacts import read_stage_artifact
    artifact=read_stage_artifact(output,plan,include_records=True)
    if not artifact:return
    for row in artifact["records"]:
        if row.get("valid") is not True:continue
        try:
            stem=nd.safe_name(row["unit_id"])
            attempt=row.get("attempt_index",1)
            if attempt>1:stem+=f"-retry{attempt:03d}"
            trace=Path(output)/"progress"/(stem+".jsonl")
            raw=_read(trace,MAX_TRACE)
            rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
            if not rows or rows[0].get("event")!="unit_start" or rows[-1].get("event")!="unit_stop" or rows[-1].get("paused") is not False:continue
            if any(rows[0].get(k)!=row.get(k) for k in ("unit_id","seed","attempt")) or rows[0].get("checkpoint_sha256")!=job["checkpoint_sha256"]:continue
            steps={v["control_tick"]:v["action"] for v in rows if v.get("event")=="step"}
            if set(steps)!=set(range(1,row["steps"]+1)):continue
            actions={v["control_tick"]:v["action"] for v in rows if v.get("event")=="model_action"}
            receipt=rows[-1].get("native_capture_journal")
            expected=dict(job_id=job["job_id"],scope=_scope(output),episode=row["unit_id"],attempt=attempt,
                          checkpoint_sha256=job["checkpoint_sha256"],**job["native_diagnostics"])
            samples=_journal(output,receipt,expected)
            verified=[]
            for req,sig,mask in samples:
                t=req["identity"]["tick"]
                if t in actions and t+1 in steps and sig==action_signature(np.asarray(actions[t],dtype=np.float32))==action_signature(np.asarray(steps[t+1],dtype=np.float32)):
                    verified.append((req,sig,mask))
            yield stem,dict(kind="stage",unit_id=row["unit_id"],attempt_index=attempt,
                            trace_sha256=nd.sha(raw),checkpoint_sha256=job["checkpoint_sha256"]),verified
        except (OSError,ValueError,KeyError,TypeError):
            continue


def _full_units(output,job):
    output=Path(output)
    for path in sorted((output/"json").glob("*.json")):
        if path.is_symlink():continue
        try:
            raw=_read(path,4*1024*1024);native=json.loads(raw)
            if type(native.get("success")) is not bool or type(native.get("steps")) is not int:continue
            instance=native.get("instance_id");rollout=native.get("rollout_id")
            if type(instance) is not int or type(rollout) is not int:continue
            extra=native.get("workbench") or {}
            receipt=extra.get("native_capture_journal")
            motion=extra.get("common_motion") or {}
            rel=motion.get("relative","")
            if (not isinstance(rel,str) or not rel.startswith("diagnostics/common/") or len(Path(rel).parts)!=3
                or not Path(rel).name.endswith(".jsonl") or motion.get("identity")!={"instance_id":instance,"rollout_id":rollout}
                or motion.get("steps")!=native["steps"]):continue
            nd.safe_name(Path(rel).name)
            motion_raw=_read(output/rel,MAX_TRACE)
            if nd.sha(motion_raw)!=motion.get("sha256"):continue
            rows=[json.loads(line) for line in motion_raw.splitlines() if line.strip()]
            if not rows or rows[0].get("event")!="start" or rows[-1]!={"event":"stop","steps":native["steps"]}:continue
            actions={r["tick"]:r["action"] for r in rows if r.get("event")=="step"}
            if set(actions)!=set(range(1,native["steps"]+1)):continue
            episode=f"full-i{instance}-r{rollout}"
            expected=dict(job_id=job["job_id"],scope=_scope(output),episode=episode,attempt=1,
                          checkpoint_sha256=job["checkpoint_sha256"],**job["native_diagnostics"])
            verified=[]
            for req,sig,mask in _journal(output,receipt,expected):
                tick=req["identity"]["tick"]
                if tick+1 in actions and sig==action_signature(np.asarray(actions[tick+1],dtype=np.float32)):
                    verified.append((req,sig,mask))
            yield nd.safe_name(path.stem),dict(kind="full",instance_id=instance,rollout_id=rollout,
                result_sha256=nd.sha(raw),motion_sha256=nd.sha(motion_raw),checkpoint_sha256=job["checkpoint_sha256"]),verified
        except (OSError,ValueError,KeyError,TypeError):
            continue


def _fetch(serve,requests):
    """Fixed-path batched read via the existing verified server host."""
    root=Path(serve["native_diagnostic_output"])
    if not root.is_absolute() or ".." in root.parts:raise ValueError("unregistered diagnostic root")
    remote=serve.get("external_verifier")
    for start in range(0,len(requests),MAX_FETCH):
        group=requests[start:start+MAX_FETCH]
        names={req["request_id"]:nd.relative(req).as_posix() for req,_,_ in group}
        if remote:
            code=r'''
import json
from pathlib import Path
root=Path(ROOT).resolve()
out={}
for rid,rel in NAMES.items():
    path=root/rel
    try:
        if path.is_symlink() or not path.resolve().is_relative_to(root) or path.stat().st_size>LIMIT:continue
        out[rid]=json.loads(path.read_bytes())
    except (OSError,ValueError):pass
print(json.dumps(out,allow_nan=False,separators=(",",":")))
'''
            prefix="ROOT="+repr(str(root))+"\nNAMES="+repr(names)+"\nLIMIT="+str(nd.MAX_RECORD)+"\n"
            response=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=5",remote["ssh_host"],"python3 -"],
                input=prefix+code,text=True,capture_output=True,timeout=40)
            if response.returncode or len(response.stdout)>MAX_FETCH*nd.MAX_RECORD*2:return
            values=json.loads(response.stdout)
        else:
            values={}
            for rid,rel in names.items():
                try:values[rid]=json.loads(_read(root/rel,nd.MAX_RECORD))
                except (OSError,ValueError):pass
        for req,sig,evidence in group:
            mask=evidence.get('target_masks') if isinstance(evidence,dict) else None
            row=values.get(req["request_id"])
            if (not isinstance(row,dict) or row.get("schema")!=nd.SCHEMA or row.get("request")!=req
                or row.get("returned_action")!=sig or not isinstance(row.get("capture"),dict)):continue
            if len(nd.encode(row))>nd.MAX_RECORD:continue
            result=dict(control_tick=req["identity"]["tick"],request_id=req["request_id"],
                        observation_sha256=req["observation_sha256"],capture=row["capture"],
                        observation_fields=req["fields"])
            for key in ("raw_observation","raw_observation_error","target_mask_error"):
                if evidence.get(key) is not None:result[key]=evidence[key]
            if mask:
                try:
                    from .target_mask_capture import aligned_target_metrics
                    result["target_masks"]=aligned_target_metrics(row["capture"],mask,req)
                except Exception:pass
            yield result


def collect(output,serve,evaluate):
    output=Path(output)
    owner=Path(evaluate.get("owner_output",str(output))).resolve()
    job=json.loads(_read(owner/"job.json",4*1024*1024))
    if not nd.config(job.get("native_diagnostics")):return
    if job.get("checkpoint_sha256")!=serve.get("checkpoint_sha256"):raise ValueError("checkpoint mismatch")
    units=_stage_units(output,job,evaluate["stage_plan"]) if evaluate.get("stage_plan") else _full_units(output,job)
    for stem,identity,requests in units:
        try:
            rows=sorted(_fetch(serve,requests),key=lambda r:r["control_tick"])
            data=dict(schema=nd.SCHEMA,identity=identity,configuration=job["native_diagnostics"],
                      requested=len(requests),samples=rows)
            raw=nd.encode(data)
            if len(raw)>MAX_PUBLISHED:continue
            path=output/"diagnostics/native"/(stem+".json")
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix(".pending-"+uuid.uuid4().hex)
            try:
                with temp.open("xb") as f:f.write(raw)
                import os
                os.link(temp,path)
            finally:temp.unlink(missing_ok=True)
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
            continue
