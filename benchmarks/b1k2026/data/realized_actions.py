"""Separate B1K2026 action-label view; original data and RGB are immutable."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

from .manifest import digest, native_statistics, verify_manifest

VERSION = 'task40-realized-qnext-v001'
DESTINATION = Path('/nvme3/datasets/b1k2026-task40-realized-qnext-v001')
GROUPS = ((53, 3, 4), (3, 7, 7), (28, 15, 7))
EVIDENCE = {
    'fixed_tracking': '20261212-143355-79392ad8',
    'local_relabel_replay': '20261212-151541-cff91ded',
    'full_relabel_replay': '20261212-151549-57aad346',
    'source_episode': 8000, 'start_frame': 1740,
    'original_grasp_steps': 295, 'local_grasp_steps': 294,
    'full_grasp_steps': 287, 'scope': 'single training episode grasp phase; not model or full-task validation',
}


def relabel_episode(state, action):
    import numpy as np
    if (state.ndim != 2 or state.shape[1] != 61 or
            action.shape != (len(state), 23) or len(state) < 2 or
            not np.isfinite(state).all() or not np.isfinite(action).all()):
        raise ValueError('invalid native episode')
    # No next episode leakage: terminal row holds last measured position.
    future = np.concatenate([state[1:], state[-1:]], axis=0)
    corrected = action.copy()
    for s, p, d in GROUPS:
        corrected[:, p:p+d] = future[:, s:s+d]
    return corrected


def rewrite_table(table, expected):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    eid = table['episode_index'].to_numpy(zero_copy_only=False)
    frame = table['frame_index'].to_numpy(zero_copy_only=False)
    qcol, acol = [table[k].combine_chunks() for k in ('observation.state', 'action')]
    for col, dim in ((qcol,61), (acol,23)):
        if not pc.all(pc.equal(pc.list_value_length(col),dim)).as_py():
            raise ValueError('incorrect native feature width')
    q=qcol.flatten().to_numpy(zero_copy_only=False).reshape(-1,61)
    a=acol.flatten().to_numpy(zero_copy_only=False).reshape(-1,23)
    corrected=a.copy()
    stats={}
    for ep in np.unique(eid):
        rows=np.flatnonzero(eid==ep)
        if int(ep) not in expected or len(rows)!=expected[int(ep)] or not np.array_equal(frame[rows],np.arange(len(rows))):
            raise ValueError('episode identity or ordering mismatch')
        corrected[rows]=relabel_episode(q[rows],a[rows])
        values=corrected[rows].astype(np.float64)
        stats[int(ep)]={'min':values.min(0).tolist(),'max':values.max(0).tolist(),
            'mean':values.mean(0).tolist(),'std':values.std(0).tolist(),'count':[len(rows)],
            'q01':np.quantile(values,.01,axis=0).tolist(),'q99':np.quantile(values,.99,axis=0).tolist(),
            'max_abs_change_deg':float(np.rad2deg(np.max(np.abs(values-a[rows]))))}
    if set(stats)!=set(expected):
        raise ValueError('episode set mismatch')
    if not np.array_equal(corrected[:,[0,1,2,14,22]], a[:,[0,1,2,14,22]]):
        raise ValueError('non-joint command changed')
    new=pa.array(corrected.tolist(),type=acol.type)
    result=table.set_column(table.schema.get_field_index('action'),table.schema.field('action'),new)
    return result,stats


def build(source_manifest, upstream, output, destination=DESTINATION):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .audit import episode_rows
    source_manifest=Path(source_manifest).resolve(strict=True)
    destination=Path(destination)
    if destination.exists():
        raise ValueError('version already exists; never overwrite published data')
    original=verify_manifest(source_manifest)
    source_sha=digest(source_manifest)
    if [len(original['views'][k]['episodes']) for k in ('train','validation')]!=[180,20]:
        raise ValueError('unexpected task40 split')
    if any(v['tasks']!=[40] for v in original['views'].values()):
        raise ValueError('task40 only')
    stage=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent))
    output=Path(output)
    try:
        manifest=json.loads(json.dumps(original))
        manifest['source']=str(source_manifest.parent)
        manifest['source_files']={}
        manifest['derivation']=dict(version=VERSION,parent_manifest=str(source_manifest),
            parent_manifest_sha256=source_sha,formula='a_joint[t]=q_joint[min(t+1,T-1)]',
            relative_chunk='a_joint[t+k]-q_joint[t]',terminal='hold last measured q, never cross episode',
            groups='both arms and torso; base and grippers unchanged',evidence=EVIDENCE,
            timing='next-state convention tested by physical replay; collection timing not independently certified',
            normalization='native absolute and relative statistics regenerated for each split; use train Q01/Q99 in comparison',
            scope='derived dataset, not proof of closed-loop policy improvement')
        manifest['statistics_scope']='each split independently; training uses train statistics only'
        report_views={}
        for split in ('train','validation'):
            old=original['views'][split]; src=Path(old['path'])
            dst=stage/split
            dst.mkdir()
            shutil.copytree(src/'meta',dst/'meta',symlinks=False)
            for cache in ('stats.json','relative_stats.json'):
                (dst/'meta'/cache).unlink(missing_ok=True)
            for rel, target in old['videos'].items():
                p=dst/rel;p.parent.mkdir(parents=True,exist_ok=True);p.symlink_to(target)
            records=episode_rows(src)
            info=json.loads((src/'meta/info.json').read_text())
            byfile={}
            for r in records:
                rel=info['data_path'].format(chunk_index=r['data/chunk_index'],file_index=r['data/file_index'])
                byfile.setdefault(rel,{})[r['episode_index']]=int(r['length'])
            all_stats={}
            for rel,expected in sorted(byfile.items()):
                original_path=src/rel
                table=pq.read_table(original_path)
                corrected,stats=rewrite_table(table,expected)
                p=dst/rel;p.parent.mkdir(parents=True,exist_ok=True)
                pq.write_table(corrected,p)
                all_stats.update(stats)
                manifest['source_files'][split+'/'+rel]=digest(original_path)
                print(json.dumps(dict(event='relabel_parquet',split=split,file=rel,episodes=len(stats))),flush=True)
            if set(all_stats)!=set(old['episodes']):
                raise ValueError('incomplete split')
            # Refresh any pre-existing per-episode action statistics rather than
            # leaving inconsistent cached metadata. Preserve schema and other fields.
            for epfile in (dst/'meta/episodes').rglob('*.parquet'):
                t=pq.read_table(epfile)
                ids=t['episode_index'].to_pylist()
                for i,name in enumerate(t.column_names):
                    if name.startswith('stats/action/'):
                        key=name.rsplit('/',1)[-1]
                        if key not in next(iter(all_stats.values())):
                            raise ValueError('unknown episode action statistic '+name)
                        values=[all_stats[e][key] for e in ids]
                        if pa.types.is_integer(t.schema.field(i).type):
                            values=[v[0] for v in values]
                        t=t.set_column(i,t.schema.field(i),pa.array(values,type=t.schema.field(i).type))
                pq.write_table(t,epfile)
            print(json.dumps(dict(event='native_statistics_start',split=split)),flush=True)
            native_statistics(dst,Path(upstream))
            for cache in ('stats.json','relative_stats.json'):
                if not (dst/'meta'/cache).is_file():
                    raise ValueError('missing regenerated '+cache)
            view=manifest['views'][split]
            view['path']=str(dst)
            view['files']={rel:digest(dst/rel) for rel in old['files']}
            report_views[split]=dict(episodes=len(all_stats),rows=old['rows'],
                max_abs_change_deg=max(v['max_abs_change_deg'] for v in all_stats.values()),
                statistics_sha256={f:digest(dst/'meta'/f) for f in ('stats.json','relative_stats.json')})
        if digest(source_manifest)!=source_sha:
            raise ValueError('source manifest changed')
        # Verify staging before publishing, then update path identity atomically.
        manifest_path=stage/'data_manifest.json'
        manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False))
        verify_manifest(manifest_path)
        for split in ('train','validation'):
            manifest['views'][split]['path']=str(destination/split)
        manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if destination.exists():
            raise ValueError('destination appeared during build')
        os.rename(stage,destination)
        final_manifest=destination/'data_manifest.json'
        verify_manifest(final_manifest)
        report=dict(passed=True,version=VERSION,manifest=str(final_manifest),
            manifest_sha256=digest(final_manifest),parent_manifest_sha256=source_sha,
            views=report_views,derivation=manifest['derivation'],
            a100_training_ready=False,policy_validation=False)
        temporary=output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2,allow_nan=False))
        os.replace(temporary,output)
        print('REALIZED_ACTIONS_RESULT '+json.dumps(report,allow_nan=False),flush=True)
        return report
    except BaseException:
        if stage.exists():
            print('Unpublished staging retained at '+str(stage),flush=True)
        raise
