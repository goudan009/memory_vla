"""Read-only paired audit of the exact published qnext data view."""
import json
import os
from pathlib import Path

from .manifest import digest, verify_manifest
from .realized_actions import DESTINATION, GROUPS
from .audit import episode_rows

PARENT_SHA='24d71f4d7ff2a8a5832e95598789a0dbc7f378aacecf6fe5e03c29c46d5217fc'
CHILD_SHA='3fe1049126ddf1c37a6ac7b6d5e81e2daf72f92854d7759e018533db875084d5'
NAMES=['torso.J'+str(i) for i in range(1,5)]+['left_arm.J'+str(i) for i in range(1,8)]+['right_arm.J'+str(i) for i in range(1,8)]
STATE_IDS=[i for s,p,d in GROUPS for i in range(s,s+d)]
ACTION_IDS=[i for s,p,d in GROUPS for i in range(p,p+d)]
THRESHOLDS=(1,5,10,20,45)
# torso first axes include prismatic DOFs; do not interpret them as degrees.
# Report native units and per-axis values; angles use degrees only for arm.
def metrics(q,a,b):
    import numpy as np
    future=np.concatenate([q[1:],q[-1:]],axis=0)
    if not np.array_equal(b,future):
        raise ValueError('qnext mapping mismatch')
    delta=b-a
    state_step=b-q
    command_step=np.diff(a,axis=0,append=a[-1:])
    return delta,state_step,command_step

def audit(parent_manifest, output):
    import numpy as np
    import pyarrow.parquet as pq
    parent_manifest=Path(parent_manifest)
    child_manifest=DESTINATION/'data_manifest.json'
    if digest(parent_manifest)!=PARENT_SHA or digest(child_manifest)!=CHILD_SHA:
        raise ValueError('audit requires exact published dataset pair')
    old=verify_manifest(parent_manifest);new=verify_manifest(child_manifest)
    if new['derivation']['parent_manifest_sha256']!=PARENT_SHA:
        raise ValueError('parent identity mismatch')
    views={};all_issues=[]
    for split in ('train','validation'):
        src=old['views'][split];dst=new['views'][split]
        if src['episodes']!=dst['episodes'] or src['videos']!=dst['videos'] or src['video_spans']!=dst['video_spans']:
            raise ValueError('split/video identity changed')
        sp=Path(src['path']);dp=Path(dst['path'])
        records=episode_rows(sp)
        new_records=episode_rows(dp)
        def strip(r):return {k:v for k,v in r.items() if not k.startswith('stats/action/')}
        if [strip(r) for r in records]!=[strip(r) for r in new_records]:
            raise ValueError('non-action episode metadata changed')
        ep_map={r['episode_index']:r for r in records}
        arrays={k:[] for k in ('correction','actual_step','command_step','actual_position','original_target')}
        peaks={k:[] for k in ('correction','actual_step','command_step')}
        static_sum=np.zeros(18);static_old=np.zeros(18);static_count=np.zeros(18,dtype=np.int64)
        seen=set();rows=0
        for rel in sorted(k for k in src['files'] if k.startswith('data/')):
            t=pq.read_table(sp/rel);u=pq.read_table(dp/rel)
            if t.schema!=u.schema or len(t)!=len(u):raise ValueError('schema/row mismatch')
            for col in t.column_names:
                if col!='action' and not t[col].equals(u[col]):
                    raise ValueError('non-action column changed '+col)
            e=t['episode_index'].to_numpy();f=t['frame_index'].to_numpy()
            time=t['timestamp'].to_numpy()
            def mat(tab,key,n):return tab[key].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1,n).astype(np.float64)
            raw_q=mat(t,'observation.state',61);raw_a=mat(t,'action',23);raw_b=mat(u,'action',23)
            if not all(np.isfinite(v).all() for v in (raw_q,raw_a,raw_b)):raise ValueError('nonfinite value')
            if not np.array_equal(raw_a[:,[0,1,2,14,22]],raw_b[:,[0,1,2,14,22]]):raise ValueError('base/gripper changed')
            for ep in np.unique(e):
                ep=int(ep);ids=np.flatnonzero(e==ep);n=len(ids)
                if ep in seen or ep not in ep_map or n!=ep_map[ep]['length'] or not np.array_equal(f[ids],np.arange(n)):
                    raise ValueError('episode boundary/length mismatch')
                if not np.allclose(time[ids],np.arange(n)/30,atol=2e-5,rtol=0):raise ValueError('timestamp mismatch')
                seen.add(ep);rows+=n
                q=raw_q[ids][:,STATE_IDS];a=raw_a[ids][:,ACTION_IDS];b=raw_b[ids][:,ACTION_IDS]
                d,v,w=metrics(q,a,b)
                for k,x in [('correction',d),('actual_step',v),('command_step',w),('actual_position',q),('original_target',a)]:
                    arrays[k].append(x.astype(np.float32))
                for k,x in [('correction',d),('actual_step',v),('command_step',w)]:
                    # Track the top joint per episode plus neighbors; preserve native units.
                    rank=np.unravel_index(np.argmax(np.abs(x)),x.shape)
                    i,j=map(int,rank)
                    peaks[k].append(dict(episode=ep,frame=i,joint=NAMES[j],action_index=ACTION_IDS[j],value_rad_or_m=float(x[i,j]),
                        deg_if_angular=float(np.rad2deg(x[i,j])),terminal=i==n-1,
                        neighbors=[dict(frame=z,state=float(q[z,j]),original=float(a[z,j]),corrected=float(b[z,j]),
                            step=float(v[z,j])) for z in range(max(0,i-3),min(n,i+4))]))
                if n>=17:
                    qw=np.lib.stride_tricks.sliding_window_view(q,17,axis=0)
                    aw=np.lib.stride_tricks.sliding_window_view(a,16,axis=0)[:len(qw)]
                    mask=(np.ptp(qw,axis=-1)<=np.deg2rad(.1))&(np.ptp(aw,axis=-1)<=np.deg2rad(.1))
                    static_count+=mask.sum(0);static_sum+=(v[:len(mask)]*mask).sum(0);static_old+=((a-q)[:len(mask)]*mask).sum(0)
            print(json.dumps(dict(event='audit_parquet',split=split,file=rel,episodes=len(seen),rows=rows)),flush=True)
        if seen!=set(src['episodes']) or rows!=src['rows']:raise ValueError('incomplete audit')
        out=dict(episodes=len(seen),rows=rows,exact_mapping=True,unchanged_non_action=True,unchanged_base_grippers=True,
            metrics={},static_arm_bias={})
        for k,parts in arrays.items():
            x=np.concatenate(parts,axis=0)
            # Mixed torso types retained in native units. Arm radians -> degrees.
            arm=np.rad2deg(x[:,4:].astype(np.float64))
            absarm=np.abs(arm)
            out['metrics'][k]=dict(arm_abs_percentiles_deg=dict(zip(['p50','p95','p99','p99.9','p99.99','max'],np.quantile(absarm,[.5,.95,.99,.999,.9999,1]).tolist())),
                arm_counts_over_deg={str(t):int((absarm>t).sum()) for t in THRESHOLDS},
                arm_frames_over_deg={str(t):int((absarm>t).any(1).sum()) for t in THRESHOLDS},
                per_joint_native_min=x.min(0).tolist(),per_joint_native_max=x.max(0).tolist())
            if k in peaks:
                out['metrics'][k]['top5_episode_peaks']=sorted(peaks[k],key=lambda r:abs(r['value_rad_or_m']),reverse=True)[:5]
        for j in range(4,18):
            out['static_arm_bias'][NAMES[j]]=dict(count=int(static_count[j]),original_mean_deg=float(np.rad2deg(static_old[j]/max(1,static_count[j]))),
                corrected_mean_deg=float(np.rad2deg(static_sum[j]/max(1,static_count[j]))))
        for filename in ('stats.json','relative_stats.json'):
            stats=json.loads((dp/'meta'/filename).read_text())
            groups= ['action'] if filename=='stats.json' else ['left_arm','right_arm','torso']
            for group in groups:
                st=stats[group];lo=np.asarray(st['q01']);hi=np.asarray(st['q99'])
                if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo>hi).any():
                    raise ValueError('invalid Q01/Q99 '+group)
                out.setdefault('quantiles',{})[filename+':'+group]=dict(shape=list(lo.shape),zero_width=int((hi==lo).sum()),min_width=float((hi-lo).min()))
        # Candidate data is exact qnext, but large measured jumps are not automatically acceptable.
        if out['metrics']['actual_step']['arm_counts_over_deg']['10']:
            all_issues.append(split+': measured one-frame arm motion exceeds 10 degrees; inspect source and physical feasibility')
        views[split]=out
    result=dict(passed=True,training_clearance=False,scope='exact data conversion audit, not simulator/controller limit or policy certification',
        parent_manifest_sha256=PARENT_SHA,manifest_sha256=CHILD_SHA,joint_order=NAMES,
        warnings=all_issues,views=views)
    output=Path(output);tmp=output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2));os.replace(tmp,output)
    for split,v in views.items():
        compact=dict(split=split,rows=v['rows'],metrics={k:{'percentiles':m['arm_abs_percentiles_deg'],'counts':m['arm_counts_over_deg'],'peak':m.get('top5_episode_peaks',[None])[0]} for k,m in v['metrics'].items() if k in ('correction','actual_step','command_step')},static=v['static_arm_bias'],quantiles=v['quantiles'])
        print('QNEXT_AUDIT '+json.dumps(compact,allow_nan=False),flush=True)
    return result
