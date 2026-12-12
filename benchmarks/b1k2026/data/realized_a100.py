"""Fixed remote dataset preparation; no model, no GPU, no source overwrite."""
import argparse
import json
import os
from pathlib import Path
from .manifest import digest,verify_manifest
from .realized_actions import build,DESTINATION
from ..relative_quantile import TAG,GROUPS,effective_statistics,bounds_digest
from ..contracts import STATE_GROUPS_2026,ACTION_GROUPS

PARENT=Path('/nvme3/datasets/b1k2026-v0_0-task40-a100/data_manifest.json')
PARENT_SHA='2c8239dd5fb95c9aca77317b42b32fccf5b2db18c2d62bce94946453b912a786'
MANIFEST=DESTINATION/'data_manifest.json'
RECEIPT=DESTINATION/'a100-acceptance.json'
UPSTREAM=Path('/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9')
EXPECTED_BOUNDS='a11b1cea7da1d9aa2f985be2318e069dd904a01b04697f6041424dab3ca523c3'

def reference_statistics():
    view=DESTINATION/'train'
    s=json.loads((view/'meta/stats.json').read_text())
    r=json.loads((view/'meta/relative_stats.json').read_text())
    out={}
    for group,slices in [('state',STATE_GROUPS_2026),('action',ACTION_GROUPS)]:
        item=s['observation.state' if group=='state' else 'action']
        out[group]={k:{field:value[a:b] for field,value in item.items() if field in ('min','max','mean','std','q01','q99')} for k,(a,b) in slices.items()}
    out['relative_action']={k:r[k] for k in GROUPS}
    return {TAG:out}

def accepted():
    receipt=json.loads(RECEIPT.read_text())
    if (receipt.get('passed') is not True or receipt.get('parent_manifest_sha256')!=PARENT_SHA
        or digest(PARENT)!=PARENT_SHA or receipt.get('manifest_sha256')!=digest(MANIFEST)
        or receipt.get('effective_bounds_sha256')!=EXPECTED_BOUNDS):
        raise ValueError('A100 corrected dataset not certified')
    ref=reference_statistics()
    if bounds_digest(effective_statistics(ref))!=EXPECTED_BOUNDS:
        raise ValueError('new train Q01/Q99 differ from audited local bounds')
    return receipt

def prepare():
    if digest(PARENT)!=PARENT_SHA:
        raise ValueError('A100 source differs from exact Train011 manifest')
    verify_manifest(PARENT)
    if RECEIPT.exists():
        return accepted()
    # Build only if absent; a previously published data directory is audited
    # instead of overwritten. Keep build receipt outside immutable data view.
    if not MANIFEST.exists():
        build(PARENT,UPSTREAM,DESTINATION.parent/'task40-realized-qnext-a100-build.json')
    old=verify_manifest(PARENT);new=verify_manifest(MANIFEST)
    if new.get('derivation',{}).get('parent_manifest_sha256')!=PARENT_SHA:
        raise ValueError('wrong parent data')
    import numpy as np
    import pyarrow.parquet as pq
    from .realized_actions import relabel_episode
    from .audit import episode_rows
    out={}
    for split in ('train','validation'):
        a,b=old['views'][split],new['views'][split]
        if any(a[k]!=b[k] for k in ('episodes','rows','videos','video_spans')):
            raise ValueError('data identity changed '+split)
        n=0;seen=set()
        for rel in sorted(k for k in a['files'] if k.startswith('data/')):
            t=pq.read_table(Path(a['path'])/rel);u=pq.read_table(Path(b['path'])/rel)
            if t.schema!=u.schema or len(t)!=len(u):raise ValueError('schema mismatch')
            if any(not t[k].equals(u[k]) for k in t.column_names if k!='action'):raise ValueError('non-action mismatch')
            def mat(tab,key,d):return tab[key].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1,d)
            q,x,y=mat(t,'observation.state',61),mat(t,'action',23),mat(u,'action',23)
            e=t['episode_index'].to_numpy();f=t['frame_index'].to_numpy()
            for ep in np.unique(e):
                ids=np.flatnonzero(e==ep)
                if int(ep) in seen or not np.array_equal(f[ids],np.arange(len(ids))):raise ValueError('episode frame mismatch')
                if not np.array_equal(relabel_episode(q[ids],x[ids]),y[ids]):raise ValueError('incorrect relabel')
                seen.add(int(ep));n+=len(ids)
            print(json.dumps(dict(event='a100_pair_audit',split=split,rows=n,episodes=len(seen))),flush=True)
        if seen!=set(a['episodes']) or n!=a['rows']:raise ValueError('incomplete split')
        out[split]=dict(rows=n,episodes=len(seen))
    ref=reference_statistics()
    sha=bounds_digest(effective_statistics(ref))
    if sha!=EXPECTED_BOUNDS:raise ValueError('A100 effective percentile bounds differ from 4090 validated data: '+sha)
    result=dict(passed=True,manifest=str(MANIFEST),manifest_sha256=digest(MANIFEST),
        parent_manifest_sha256=PARENT_SHA,effective_bounds_sha256=sha,views=out,
        local_audit='20261212-163347-99a46f5e',policy_validation=False)
    tmp=RECEIPT.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));os.replace(tmp,RECEIPT)
    return result

if __name__=='__main__':
    print('QNEXT_A100_RESULT '+json.dumps(prepare(),allow_nan=False),flush=True)
