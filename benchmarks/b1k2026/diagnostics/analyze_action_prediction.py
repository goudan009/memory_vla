"""CPU-only analysis of already captured native action boundaries; no forwards."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.b1k2026.diagnostics.action_prediction import GROUPS


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with np.load(root / 'actions.npz') as archive:
        data = {key: archive[key] for key in archive.files}
    samples = json.loads((root / 'samples.json').read_text())
    spec = json.loads((root / 'spec.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    params = json.loads((root / 'effective_normalization.json').read_text())
    p, h, z = data['absolute'], data['human'], data['raw_chunk'][:, :16, :23]
    state = data['state']
    reference = np.zeros_like(p)
    low = np.zeros((16, 23)); high = np.zeros_like(low)
    action_offset = state_offset = 0
    for group, dim in GROUPS:
        low[:, action_offset:action_offset+dim] = params[group]['min']
        high[:, action_offset:action_offset+dim] = params[group]['max']
        if group in ('torso', 'left_arm', 'right_arm'):
            reference[:, :, action_offset:action_offset+dim] = state[:, None, state_offset:state_offset+dim]
        action_offset += dim
        state_offset += 2 if 'gripper' in group else dim
    scale = (high-low)/2
    formula = (np.clip(z, -1, 1)+1)*scale+low+reference
    assert np.max(np.abs(formula-p)) < 1e-5
    result = dict(model=summary['model'], samples=len(samples),
                  formula_max_error=float(np.max(np.abs(formula-p))),
                  source_actions_sha256=sha(root/'actions.npz'),
                  source_samples_sha256=sha(root/'samples.json'), splits={})
    anchors, horizons, rows, plots = [], [], [], []
    for split in ('train', 'validation'):
        mask = np.array([s['split'] == split for s in samples])
        indices = np.flatnonzero(mask)
        joint_rows = []
        for k in range(23):
            e = p[mask, :, k]-h[mask, :, k]
            record = dict(action_index=k, mae=float(np.abs(e).mean()), bias=float(e.mean()),
                roundtrip_mae=float(np.abs(data['roundtrip'][mask, :, k]-h[mask, :, k]).mean()),
                roundtrip_max=float(np.abs(data['roundtrip'][mask, :, k]-h[mask, :, k]).max()))
            if str(k) in spec['limits']:
                lo, hi = spec['limits'][str(k)]
                safe_low = np.divide(lo-reference[:, :, k]-low[:, k], scale[:, k],
                    out=np.zeros_like(reference[:, :, k]), where=scale[:, k]!=0)-1
                safe_high = np.divide(hi-reference[:, :, k]-low[:, k], scale[:, k],
                    out=np.zeros_like(reference[:, :, k]), where=scale[:, k]!=0)-1
                bad = (p[:, :, k]<lo-1e-4)|(p[:, :, k]>hi+1e-4)
                # State-dependent physical safe interval, expressed in THIS model's normalized coordinates.
                normalized_bad = ((np.clip(z[:, :, k],-1,1)<safe_low-1e-4/np.maximum(scale[:, k],1e-12)) |
                    (np.clip(z[:, :, k],-1,1)>safe_high+1e-4/np.maximum(scale[:, k],1e-12)))
                # Nonzero scales hold for all audited arm/torso channels.
                if np.all(scale[:, k]>0):
                    assert np.array_equal(bad, normalized_bad)
                record.update(outside_count=int(bad[mask].sum()), count=int(e.size),
                    unsafe_clipped_normalized_count=int(normalized_bad[mask].sum()),
                    human_min=float(h[mask,:,k].min()), human_max=float(h[mask,:,k].max()),
                    denormalized_min=float(data['denormalized'][mask,:,k].min()),
                    denormalized_max=float(data['denormalized'][mask,:,k].max()))
            joint_rows.append(record)
            for t in range(16):
                er = e[:, t]
                hr = dict(split=split, action_index=k, horizon=t, count=len(er),
                    mae=float(np.abs(er).mean()), bias=float(er.mean()), rmse=float(np.sqrt((er*er).mean())))
                if str(k) in spec['limits']:
                    lo, hi = spec['limits'][str(k)]
                    hr['outside_fraction'] = float(((p[mask,t,k]<lo-1e-4)|(p[mask,t,k]>hi+1e-4)).mean())
                horizons.append(hr)
        result['splits'][split] = joint_rows
        for i in indices:
            for k in range(23):
                e = p[i,:,k]-h[i,:,k]
                ar = dict(split=split, episode=samples[i]['episode'], frame=samples[i]['frame'],
                    action_index=k, mae=float(np.abs(e).mean()), bias=float(e.mean()),
                    prediction_step_mae=float(np.abs(np.diff(p[i,:,k])).mean()),
                    human_step_mae=float(np.abs(np.diff(h[i,:,k])).mean()))
                if str(k) in spec['limits']:
                    lo, hi = spec['limits'][str(k)]
                    ar['outside_count'] = int(((p[i,:,k]<lo-1e-4)|(p[i,:,k]>hi+1e-4)).sum())
                anchors.append(ar)
        fig, axes = plt.subplots(3, 6, figsize=(21, 10), sharex=True)
        for ax, k in zip(axes.flat, list(range(3,14))+list(range(15,22))):
            e = p[mask,:,k]-h[mask,:,k]
            ax.plot(np.abs(e).mean(0), label='MAE vs demo')
            ax.plot(e.mean(0), label='bias vs demo')
            ax.axhline(0, color='gray', lw=.5)
            ax.set_title(f'action {k} (rad)'); ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f"{summary['model']} / {split}: error by chunk horizon (100 anchors)")
        fig.tight_layout(); name=f'errors_{split}.png'; fig.savefig(root/name,dpi=130); plt.close(fig); plots.append(name)
        for k in (18,20):
            lo, hi = spec['limits'][str(k)]
            violation = np.maximum(np.maximum(lo-p[:,:,k],p[:,:,k]-hi),0).max(1)
            error = np.abs(p[:,:,k]-h[:,:,k]).mean(1)
            for criterion, values in [('error',error), ('violation',violation)]:
                i = int(indices[np.argmax(values[mask])])
                mn, mx = low[:,k], high[:,k]
                sc = scale[:,k]
                r = reference[i,:,k]
                safe_lo=(lo-r-mn)/sc-1; safe_hi=(hi-r-mn)/sc-1
                fig, axs = plt.subplots(1,3,figsize=(16,4))
                axs[0].plot(z[i,:,k],label='raw network z')
                axs[0].plot(np.clip(z[i,:,k],-1,1),label='clipped z',ls=':')
                axs[0].fill_between(range(16),safe_lo,safe_hi,color='green',alpha=.12,label='state-dependent safe interval')
                axs[0].axhline(-1,color='gray',ls=':');axs[0].axhline(1,color='gray',ls=':')
                axs[0].set_title('Native normalized representation')
                axs[1].plot(data['denormalized'][i,:,k],label='denormalized relative (rad)')
                axs[1].plot(h[i,:,k]-r,label='demo minus same state (rad)')
                axs[1].set_title('Relative displacement')
                axs[2].plot(p[i,:,k],label='absolute target')
                axs[2].plot(h[i,:,k],label='human action')
                axs[2].plot(r,label='current observed joint',ls=':')
                axs[2].axhline(lo,color='red',ls='--',label='physical limits');axs[2].axhline(hi,color='red',ls='--')
                axs[2].set_title('Absolute angle (rad); no simulator rollout')
                for ax in axs:
                    ax.grid(alpha=.2);ax.set_xlabel('chunk horizon index');ax.legend(fontsize=7)
                s=samples[i]
                fig.suptitle(f"{summary['model']} {split} right{k-14}, worst {criterion}: episode {s['episode']} frame {s['frame']}")
                fig.tight_layout();name=f'right{k-14}_{split}_worst_{criterion}.png'
                fig.savefig(root/name,dpi=140);plt.close(fig);plots.append(name)
    # All 23 physical/controller action channels, while retaining the full 40x132 raw chunk in NPZ.
    for i,s in enumerate(samples):
        for t in range(16):
            for k in range(23):
                rows.append(dict(split=s['split'],episode=s['episode'],frame=s['frame'],seed=s['seed'],
                    horizon=t,action_index=k,raw_normalized=float(z[i,t,k]),
                    denormalized=float(data['denormalized'][i,t,k]),reference=float(reference[i,t,k]),
                    absolute=float(p[i,t,k]),human=float(h[i,t,k]),
                    target_roundtrip=float(data['roundtrip'][i,t,k])))
    table(root/'action_rows.csv',rows);table(root/'anchor_statistics.csv',anchors);table(root/'horizon_statistics.csv',horizons)
    result['plots']=plots
    save(root/'analysis.json',result)
    report=[f"# {summary['model']} action diagnosis",'',
        f"Completed {len(samples)} frozen observations; workbench job `{summary['workbench_job_id']}`.",
        'No training, simulation, or smoke run. Each split has 20 episodes / 100 anchors / 1600 action targets per joint.',
        f"Native inverse formula maximum difference: {result['formula_max_error']:.3g}.",
        'Raw 40x132 network chunks, 16x23 denormalized / absolute / human chunks and current state: `actions.npz`.',
        'Per-sample NPZ also contains all three actual image inputs and state groups; `samples.json` contains language, seed, input/noise hashes.',
        'All 23 decoded channels: `action_rows.csv`. Joint / anchor / horizon statistics: `joint_statistics.csv`, `anchor_statistics.csv`, `horizon_statistics.csv`.',
        'Continuity statistics describe differences inside a predicted chunk; they are not the executed temporal ensemble trajectory.',
        '', '| Split | Joint | MAE rad | Bias rad | Outside limits | Chunk step MAE rad |', '|---|---|---:|---:|---:|---:|']
    for split,joints in summary['statistics'].items():
        for r in joints:
            if r['action_index'] in (18,20):
                report.append(f"| {split} | {r['joint']} | {r['mae']:.6f} | {r['bias']:.6f} | {r['outside_fraction']:.4%} | {r['prediction_step_mae']:.6f} |")
    report += ['', 'Plots:']+[f'- [{name}]({name})' for name in plots]
    if summary['model'].startswith('official'):
        report += ['', 'Official 150k is Radio-task-specific. Task40 results are cross-task / OOD reference only.']
    (root/'report.md').write_text('\n'.join(report)+'\n')
    return {k:result[k] for k in ('model','samples','formula_max_error')}


def manifest(root):
    files=[dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=sha(f))
           for f in sorted(root.rglob('*')) if f.is_file() and f.name!='MANIFEST.json']
    save(root/'MANIFEST.json',dict(files=files,count=len(files),bytes=sum(f['bytes'] for f in files)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('roots',type=Path,nargs='+')
    args=parser.parse_args()
    for root in args.roots:
        print(json.dumps(analyze(root)),flush=True)
        manifest(root)


if __name__=='__main__':main()
