"""Publish independently bound diagnostics from a new finalized native stage job.

No historical promotion, replay or inferred frame matching. The raw captures
and physical chunks remain in the transferred archive. Only genuinely fresh
native model calls are rendered; a TE-only tick is explicitly unavailable.
"""
import argparse
import json
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from .episode_diagnostics import (
    _terminal, _manifest, _presentation, _safe_name, _file,
    SCHEMA, MAX_FRAMES, MAX_MANIFEST, MAX_PNG,
)
from .diagnostic_presentation import render_capture, file_sha
from benchmarks.b1k2026.evaluation.decision_binding import (
    fingerprint, validate_execution, HEX,
)
from benchmarks.b1k2026.evaluation.behavior_diagnostics import load_trace

MAX_SAMPLES = 96
MAX_ARCHIVE = 128 * 1024 * 1024
CAMERA_MAP = {
    'head': {'layout':'head','raw':'robot_r1::robot_r1:zed_link:Camera:0::rgb'},
    'left_wrist': {'layout':'left_wrist','raw':'robot_r1::robot_r1:left_realsense_link:Camera:0::rgb'},
    'right_wrist': {'layout':'right_wrist','raw':'robot_r1::robot_r1:right_realsense_link:Camera:0::rgb'},
}
QUERY_NODES = {'global':['global'],'left_arm':['link:left_arm_link7'],
               'right_arm':['link:right_arm_link7']}


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def _checked(path, sha, limit=MAX_ARCHIVE):
    path=Path(path)
    if (path.is_symlink() or not path.is_file() or path.stat().st_size>limit
            or not isinstance(sha,str) or not HEX.fullmatch(sha)
            or file_sha(path)!=sha):
        raise ValueError('invalid transferred artifact: '+str(path))
    return path


def publish(directory, archive, *, job_id, unit_id, attempt_index=1, verify_only=False):
    directory=Path(directory).resolve(strict=True)
    archive=Path(archive).resolve(strict=True)
    job=_json(_file(directory,'job.json',MAX_MANIFEST))
    if job.get('job_id')!=job_id:
        raise ValueError('registered job identity mismatch')
    from benchmarks.b1k2026.evaluation.stage_artifacts import read_stage_artifact
    plan=job['stage_plan']
    config=plan.get('bound_diagnostic')
    if not config or job.get('policy_identity',{}).get('residual_diagnostic')!='bound':
        raise ValueError('job is not a registered bound diagnostic evaluation')
    artifact=read_stage_artifact(directory,plan,include_records=True)
    if artifact is None:raise ValueError('no finalized native stage artifact')
    records=artifact['records']
    matches=[r for r in records if r.get('unit_id')==unit_id
             and r.get('attempt_index',1)==attempt_index and r.get('valid') is True]
    if len(matches)!=1:
        raise ValueError('expected one registered valid terminal attempt')
    row=matches[0]
    binding=_terminal(directory,row)
    if binding is None:
        raise ValueError('missing native trace')
    trace,stem,identity=binding
    start,states,actions,calls=load_trace(trace)
    if len(actions)!=row['steps'] or calls is None:
        raise ValueError('invalid execution sequence')
    # The simulator's own independently logged requests define completeness.
    events=[json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    requests={}
    for r in events:
        if r.get('event')=='decision_observation':
            req=r['request']; rid=req['request_id']; tick=r['control_tick']
            if (not HEX.fullmatch(rid) or rid in requests or req['identity']['control_tick']!=tick):
                raise ValueError('ambiguous simulator request')
            requests[rid]=req
    skipped=[r['control_tick'] for r in events if r.get('event')=='decision_skipped']
    request_ticks=[req['identity']['control_tick'] for req in requests.values()]
    stride=config.get('stride')
    if type(stride) is not int or stride!=10 or config.get('max_samples')!=MAX_SAMPLES:
        raise ValueError('unsupported frozen diagnostic sampling configuration')
    expected=list(range(0,row['steps'],stride))
    if not 0<len(requests)<=MAX_SAMPLES or sorted(request_ticks+skipped)!=expected:
        raise ValueError('missing, repeated or out-of-budget simulator sampling ticks')
    found={}
    for con in sorted(archive.iterdir()):
        if con.is_symlink() or not con.is_dir() or not con.name.startswith('connection-'):
            continue
        _safe_name(con.name)
        for rid in requests:
            p=con/rid
            if not p.exists():continue
            if p.is_symlink() or not p.is_dir() or rid in found:
                raise ValueError('ambiguous transferred request directory')
            found[rid]=(con,p)
    if set(found)!=set(requests):
        raise ValueError('transfer incomplete: missing independently recorded requests')
    certified=[]
    no_native=[]
    parity_checks=[]
    for rid,req in sorted(requests.items(),key=lambda x:x[1]['identity']['control_tick']):
        con,p=found[rid]
        absent=p/'no_native_call.json'
        if absent.exists():
            if absent.is_symlink() or _json(absent).get('request')!=req or (p/'complete.json').exists():
                raise ValueError('invalid TE reuse record')
            no_native.append(req['identity']['control_tick'])
            continue
        complete=_json(_file(p,'complete.json',MAX_MANIFEST))
        if complete.get('request')!=req or complete.get('connection_id')!=con.name:
            raise ValueError('completion receipt mismatch')
        n=complete.get('native_calls')
        if type(n) is not int or not 1<=n<=4:
            raise ValueError('invalid actual native call count')
        raw=_checked(p/'raw_observation.npz',complete['raw_sha256'])
        chunks=_checked(p/'physical_chunks.npz',complete['physical_chunks_sha256'])
        with np.load(raw,allow_pickle=False) as ar:
            sig=fingerprint({k:ar[k] for k in ar.files})
        if any(req[k]!=sig[k] for k in ('fields','observation_sha256')):
            raise ValueError('raw archive differs from independent wire observation')
        with np.load(chunks,allow_pickle=False) as ar:
            if set(ar.files)!={f'call{i}' for i in range(n)}:
                raise ValueError('physical chunk call count mismatch')
            for k in ar.files:
                a=ar[k]
                if a.ndim not in (2,3) or a.shape[-1]!=23 or a.dtype.kind!='f' or not np.isfinite(a).all():
                    raise ValueError('invalid physical chunk')
        call_evidence=[]
        for i in range(n):
            receipt=_json(_file(p,f'call{i}.json',MAX_MANIFEST))
            if (receipt.get('request')!=req or receipt.get('connection_id')!=con.name
                    or receipt.get('native_call')!=i or receipt.get('raw_sha256')!=complete['raw_sha256']
                    or receipt.get('physical_chunks_sha256')!=complete['physical_chunks_sha256']):
                raise ValueError('native call receipt mismatch')
            cap=_checked(p/f'call{i}.npz',receipt['capture_sha256'])
            ev=validate_execution(receipt,trace,row,job_id=job_id,
                                  checkpoint_sha256=identity['checkpoint_sha256'],capture_path=cap)
            ev.update(native_call=i,physical_chunks_sha256=complete['physical_chunks_sha256'])
            parity=receipt.get('first_capture_parity')
            if parity is not None:
                if not isinstance(parity,dict) or not parity or any(v is not True for v in parity.values()):
                    raise ValueError('native capture parity was not verified')
                parity_checks.append(req['identity']['control_tick'])
            call_evidence.append(ev)
        certified.append((req['identity']['control_tick'],p,raw,complete,call_evidence))
    if not certified or not parity_checks:
        raise ValueError('no actual fresh native capture with native parity evidence')
    result=dict(identity=identity,recorded_request_count=len(requests),
                captured_ticks=[v[0] for v in certified],te_only_ticks=no_native,client_cached_ticks=skipped)
    if verify_only:
        return result
    parent=trace.parent.parent/'diagnostics'
    if parent.is_symlink():raise ValueError('diagnostic parent symlink')
    parent.mkdir(exist_ok=True)
    target=parent/stem
    if target.exists() or target.is_symlink():
        raise ValueError('existing publication must not be overwritten')
    with tempfile.TemporaryDirectory(dir=parent,prefix='.bound-publish-') as td:
        out=Path(td)/'bundle';out.mkdir()
        frames=[];presentation=[];sources=[]
        for tick,p,raw,complete,evidence in certified:
            # First actual native call only in the existing single-sample UI;
            # all additional calls remain available in the verified archive.
            first=evidence[0]
            folder=Path(td)/f'tick{tick:06d}'
            f,entry=render_capture(p/'call0.npz',raw,folder,control_tick=tick,
                capture_sha256=first['capture_sha256'],raw_sha256=complete['raw_sha256'],
                camera_map=CAMERA_MAP,query_nodes=QUERY_NODES)
            for image in f:
                source=_checked(folder/image['file'],image['sha256'],MAX_PNG)
                os.link(source,out/image['file'])
            frames.extend(f);presentation.append(entry)
            sources.append(dict(control_tick=tick,request_id=first['request_id'],
                observation_sha256=first['observation_sha256'],capture_sha256=first['capture_sha256'],
                raw_sha256=complete['raw_sha256'],physical_chunks_sha256=complete['physical_chunks_sha256'],
                native_calls=evidence,display_native_call=0))
        if len(frames)>MAX_FRAMES or len({f['id'] for f in frames})!=len(frames):
            raise ValueError('frame budget or duplicate image ID')
        manifest=dict(schema=SCHEMA,identity=identity,control_hz=None,frames=frames,
            presentation=presentation,presentation_sources=sources,
            diagnostic_sampling=dict(request_count=len(requests),captured_ticks=result['captured_ticks'],
                                    te_only_ticks=no_native,client_cached_ticks=skipped,scope='structural_adapter_not_native_DiT'))
        _presentation(manifest,frames,row['steps'])
        payload=json.dumps(manifest,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        if len(payload)>MAX_MANIFEST:raise ValueError('manifest budget exceeded')
        (out/'manifest.json').write_bytes(payload)
        if file_sha(trace)!=identity['trace_sha256'] or target.exists():
            raise ValueError('trace or destination changed')
        os.rename(out,target)
    _,checked=_manifest(trace,stem,identity)
    return dict(result,images=len(checked['frames']),manifest_sha256=file_sha(target/'manifest.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--job-id',required=True)
    p.add_argument('--unit-id',required=True)
    p.add_argument('--attempt-index',type=int,default=1)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    print(json.dumps(publish(a.directory,a.archive,job_id=a.job_id,unit_id=a.unit_id,
          attempt_index=a.attempt_index,verify_only=a.verify_only),ensure_ascii=False))


if __name__=='__main__':
    main()
