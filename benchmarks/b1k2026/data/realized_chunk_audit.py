"""Read-only qnext acceptance; native processor, train-only quantiles, no model."""
import json
import os
from pathlib import Path
from .manifest import verify_manifest,digest
from .realized_actions import DESTINATION
from .realized_audit import CHILD_SHA,PARENT_SHA
from ..contracts import STATE_GROUPS_2026,ACTION_GROUPS,inspect_upstream
from ..relative_quantile import effective_statistics,verify_effective,TAG,GROUPS

def chunk_pair(q,a,b):
    import numpy as np
    if len(q)<16:return None
    n=len(q)-15
    ix=np.arange(n)[:,None]+np.arange(16)
    old=a[ix]-q[:n,None]
    new=b[ix]-q[:n,None]
    future=q[np.minimum(ix+1,len(q)-1)]-q[:n,None]
    if not np.array_equal(new,future):raise ValueError('incorrect relative chunk anchor')
    static=(np.ptp(q[np.minimum(np.arange(n)[:,None]+np.arange(17),len(q)-1)],axis=1)<=np.deg2rad(.1))&(np.ptp(a[ix],axis=1)<=np.deg2rad(.1))
    return old,new,static

def audit(parent_manifest,upstream,output):
    import numpy as np
    import pyarrow.parquet as pq
    from gr00t.eval.eval_b1k_wrapper import load_modality_config
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    from gr00t.data.utils import normalize_values_minmax,unnormalize_values_minmax
    parent_manifest=Path(parent_manifest)
    child=DESTINATION/'data_manifest.json'
    if digest(parent_manifest)!=PARENT_SHA or digest(child)!=CHILD_SHA:raise ValueError('dataset identity changed')
    old,new=verify_manifest(parent_manifest),verify_manifest(child)
    inspect_upstream(upstream)
    load_modality_config(str(Path(upstream)/'examples/b1k/r1pro.py'))
    cfg=MODALITY_CONFIGS[TAG]
    # Low-dimensional loader only: actual native dataset statistics slicing.
    loader=LeRobotEpisodeLoader(DESTINATION/'train',{k:cfg[k] for k in ('state','action')})
    ref={TAG:loader.get_dataset_statistics()}
    eff=effective_statistics(ref)
    # Native training-time encode and unmodified inference-time decode.
    p=StateActionProcessor({TAG:cfg},eff,use_percentiles=True,clip_outliers=True,use_relative_action=True)
    reloaded=StateActionProcessor({TAG:cfg},json.loads(json.dumps(p.statistics)),use_percentiles=True,clip_outliers=True,use_relative_action=True)
    reloaded.eval()
    bounds=verify_effective(reloaded.statistics,ref)
    zero_width={}
    for key,par in p.norm_params[TAG]['action'].items():
        lo,hi=par['min'],par['max']
        if not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError('invalid native bounds')
        if key not in GROUPS:
            idx=np.flatnonzero(np.isclose(lo,hi))
            if len(idx):zero_width[key]=[int(i) for i in idx]
    report={}
    maxerr=0.;samples=0
    # Independent vectorized all-anchor chunk check with real native normalization utilities.
    for split in ('train','validation'):
        src,dst=old['views'][split],new['views'][split]
        total=0;count=0;constant={}
        sums={k:dict(count=np.zeros(d,dtype=np.int64),old=np.zeros((16,d)),new=np.zeros((16,d)),decoded=np.zeros((16,d)),clip=np.zeros((16,d),dtype=np.int64),total=0) for k,d in GROUPS.items()}
        for rel in sorted(k for k in src['files'] if k.startswith('data/')):
            t=pq.read_table(Path(src['path'])/rel,columns=['episode_index','observation.state','action'])
            u=pq.read_table(Path(dst['path'])/rel,columns=['episode_index','action'])
            def mat(tab,key,n):return tab[key].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1,n).astype(np.float64)
            q,a,b=mat(t,'observation.state',61),mat(t,'action',23),mat(u,'action',23)
            e=t['episode_index'].to_numpy()
            if not np.array_equal(e,u['episode_index'].to_numpy()):raise ValueError('episode order changed')
            for eid in np.unique(e):
                ids=np.flatnonzero(e==eid);Q,A,B=q[ids],a[ids],b[ids];n=len(ids)-15
                if n<1:raise ValueError('short episode')
                total+=n;count+=1
                for key,d in GROUPS.items():
                    s,z=STATE_GROUPS_2026[key];i,j=ACTION_GROUPS[key]
                    oldchunk,newchunk,mask=chunk_pair(Q[:,s:z],A[:,i:j],B[:,i:j])
                    par=p.norm_params[TAG]['action'][key]
                    enc=normalize_values_minmax(newchunk,par)
                    dec=unnormalize_values_minmax(np.clip(enc,-1,1),par)
                    if not np.isfinite(dec).all():raise ValueError('nonfinite decode')
                    target=np.clip(newchunk,par['min'],par['max'])
                    err=float(np.max(np.abs(dec-target)))
                    if err>1e-5:raise ValueError('relative normalization mismatch '+key)
                    maxerr=max(maxerr,err)
                    st=sums[key];st['count']+=mask.sum(0);st['total']+=n
                    for label,x in [('old',oldchunk),('new',newchunk),('decoded',dec)]:
                        st[label]+=(x*mask[:,None,:]).sum(0)
                    st['clip']+=(np.abs(enc)>1+1e-7).sum(0)
                for key,indices in zero_width.items():
                    i,j=ACTION_GROUPS[key];par=p.norm_params[TAG]['action'][key]
                    for ix in indices:
                        val=B[:,i+ix]
                        name=key+'.'+str(ix)
                        c=constant.setdefault(name,dict(min=float('inf'),max=float('-inf'),outside=0,value=float(par['min'][ix])))
                        c['min']=min(c['min'],float(val.min()));c['max']=max(c['max'],float(val.max()))
                        c['outside']+=int((np.abs(val-c['value'])>1e-7).sum())
                # Real native processor, sampled 3 anchors from every trajectory.
                for anchor in sorted(set([0,n//2,n-1])):
                    state={k:Q[anchor:anchor+1,s:z] for k,(s,z) in STATE_GROUPS_2026.items()}
                    act={k:B[anchor:anchor+16,i:j] for k,(i,j) in ACTION_GROUPS.items()}
                    enc=p.apply_action(act,TAG,state)
                    decoded=reloaded.unapply_action(enc,TAG,state)
                    for key in GROUPS:
                        par=p.norm_params[TAG]['action'][key];s,z=STATE_GROUPS_2026[key]
                        target=np.clip(act[key]-Q[anchor,s:z],par['min'],par['max'])+Q[anchor,s:z]
                        error=float(np.max(np.abs(decoded[key]-target)))
                        if error>1e-5:raise ValueError('native sampled decode mismatch '+key)
                        maxerr=max(maxerr,error)
                        # Exact hold command must remain hold after normalization.
                    hold={k:val.copy() for k,val in act.items()}
                    for key in GROUPS:
                        hold[key]=np.repeat(state[key],16,axis=0)
                    held=reloaded.unapply_action(p.apply_action(hold,TAG,state),TAG,state)
                    for key in GROUPS:
                        if np.max(np.abs(held[key]-hold[key]))>1e-7:
                            raise ValueError('zero motion cannot be represented '+key)
                    samples+=1
            print(json.dumps(dict(event='chunk_audit',split=split,file=rel,anchors=total,episodes=count)),flush=True)
        stats={}
        for key,st in sums.items():
            denom=np.maximum(st['count'],1)[None,:]
            stats[key]=dict(static_counts=st['count'].tolist(),old_mean_native=(st['old']/denom).tolist(),
                new_mean_native=(st['new']/denom).tolist(),decoded_mean_native=(st['decoded']/denom).tolist(),
                max_clip_fraction=float((st['clip']/st['total']).max()),
                mean_clip_fraction=float(st['clip'].sum()/(st['total']*st['clip'].size)))
        report[split]=dict(episodes=count,anchors=total,groups=stats,constant_action_channels=constant)
    result=dict(passed=True,scope='all full 16-step labels and sampled real native processor reload; not trained model closed-loop proof',
        manifest_sha256=CHILD_SHA,train_stats_sha256=digest(DESTINATION/'train/meta/relative_stats.json'),
        effective_bounds_sha256=bounds,native_roundtrip_max_error=maxerr,sampled_native_chunks=samples,views=report,
        training_clearance=False,remaining='A100 same-parent provenance, dedicated recipe with new stats, physical limits and closed-loop trained-model test')
    output=Path(output);tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False));os.replace(tmp,output)
    for split,v in report.items():
        compact=dict(split=split,episodes=v['episodes'],anchors=v['anchors'],constant=v['constant_action_channels'],
            groups={k:dict(max_static_old_mean_native=float(np.max(np.abs(g['old_mean_native']))),
                max_static_new_mean_native=float(np.max(np.abs(g['new_mean_native']))),
                max_static_decoded_mean_native=float(np.max(np.abs(g['decoded_mean_native']))),
                j7_horizon_mean_deg=np.rad2deg(np.asarray(g['decoded_mean_native'])[:,-1]).tolist() if k=='left_arm' else None,
                mean_clip_fraction=g['mean_clip_fraction'],max_clip_fraction=g['max_clip_fraction']) for k,g in v['groups'].items()})
        print('QNEXT_CHUNK_AUDIT '+json.dumps(compact,allow_nan=False),flush=True)
    print('QNEXT_NATIVE_ROUNDTRIP '+json.dumps(dict(samples=samples,max_error=maxerr,effective_bounds_sha256=bounds)),flush=True)
    return result
