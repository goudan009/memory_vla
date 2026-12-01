"""Compare saved diagnostics across hosts using read-only evidence queries."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from benchmarks.b1k2026.diagnostics.analyze_action_prediction import save


EXPORT = '''
import hashlib,json
from pathlib import Path
import numpy as np
roots=json.loads(__import__('sys').argv[1])
out=[]
for name in roots:
 p=Path(name)
 with np.load(p/'actions.npz') as archive:
  arrays={k:archive[k] for k in archive.files}
 samples=json.loads((p/'samples.json').read_text())
 episode_errors={}
 for split in ('train','validation'):
  episode_errors[split]={}
  for eid in sorted({s['episode'] for s in samples if s['split']==split}):
   mask=np.array([s['split']==split and s['episode']==eid for s in samples])
   episode_errors[split][str(eid)]={str(k):float(np.abs(arrays['absolute'][mask,:,k]-arrays['human'][mask,:,k]).mean()) for k in (18,20)}
 out.append(dict(root=name,summary=json.loads((p/'summary.json').read_text()),
  analysis=json.loads((p/'analysis.json').read_text()),audit=json.loads((p/'conversion_audit.json').read_text()),
  samples=samples,episode_errors=episode_errors,
  serving_prefix_statistics={split:[dict(action_index=k,
    mae=float(np.abs(arrays['absolute'][np.array([s['split']==split for s in samples]),:5,k]-arrays['human'][np.array([s['split']==split for s in samples]),:5,k]).mean()),
    bias=float((arrays['absolute'][np.array([s['split']==split for s in samples]),:5,k]-arrays['human'][np.array([s['split']==split for s in samples]),:5,k]).mean()),
    count=500,
    outside_count=int(((arrays['absolute'][np.array([s['split']==split for s in samples]),:5,k]<json.loads((p/'spec.json').read_text())['limits'][str(k)][0]-1e-4)|(arrays['absolute'][np.array([s['split']==split for s in samples]),:5,k]>json.loads((p/'spec.json').read_text())['limits'][str(k)][1]+1e-4)).sum())) for k in (18,20)] for split in ('train','validation')},
  human_sha256=hashlib.sha256(arrays['human'].tobytes()).hexdigest(),
  state_sha256=hashlib.sha256(arrays['state'].tobytes()).hexdigest(),
  state_baseline={split:{str(k):float(np.abs(arrays['human'][np.array([s['split']==split for s in samples]),:,k]-arrays['state'][np.array([s['split']==split for s in samples]),None,k+1]).mean()) for k in (18,20)} for split in ('train','validation')}))
print(json.dumps(out))
'''


def gather(python, roots, host=None):
    argv=[python,'-c',EXPORT,json.dumps(roots)]
    if host:
        argv=['ssh','-o','BatchMode=yes',host,shlex.join(argv)]
    return json.loads(subprocess.check_output(argv,text=True))


def compare(protocol, output):
    spec=json.loads(protocol.read_text())
    python='/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python'
    values=gather(python,[m['output'] for m in spec['models'] if m['host']=='4090'])
    values += gather(python,[m['output'] for m in spec['models'] if m['host']=='A100'],'172.28.62.17')
    first=values[0]
    keys=('split','episode','frame','seed','text','observation_sha256','noise_sha256')
    checks=[]
    for v in values:
        assert len(v['samples'])==200
        matched={key:sum(a[key]==b[key] for a,b in zip(first['samples'],v['samples'])) for key in keys}
        assert all(n==200 for n in matched.values()),matched
        assert first['human_sha256']==v['human_sha256']
        assert first['state_sha256']==v['state_sha256']
        checks.append(dict(model=v['summary']['model'],matched=matched,
            human_sha256=v['human_sha256'],state_sha256=v['state_sha256'],
            formula_max_error=v['analysis']['formula_max_error']))
    models={v['summary']['model']:v for v in values}
    trend=[]
    for split in ('train','validation'):
        for k in (18,20):
            for start,end in (('train007-2000','train007-4000'),('train007-4000','train007-6000'),('train007-2000','train007-6000')):
                a=models[start]['episode_errors'][split];b=models[end]['episode_errors'][split]
                delta=np.array([b[e][str(k)]-a[e][str(k)] for e in a])
                trend.append(dict(split=split,action_index=k,start=start,end=end,episodes=len(delta),
                    mae_change=float(delta.mean()),improved_episodes=int((delta<0).sum()),
                    episode_delta_standard_error=float(delta.std(ddof=1)/np.sqrt(len(delta)))))
    # All comparisons use decoded physical targets; model-specific normalized arrays never subtracted.
    result=dict(status='DONE',protocol=str(protocol),input_equality=checks,paired_episode_trend=trend,
        models=[{k:v[k] for k in ('root','summary','analysis','audit','episode_errors','state_baseline','serving_prefix_statistics')} for v in values])
    save(output,result)
    save(Path(first['root'])/'comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for i,split in enumerate(('train','validation')):
        for j,k in enumerate((18,20)):
            ax=axs[i,j]
            for metric,label in [('mae','MAE rad'),('prediction_step_mae','chunk step MAE rad')]:
                ys=[next(r[metric] for r in models[f'train007-{s}']['summary']['statistics'][split] if r['action_index']==k) for s in (2000,4000,6000)]
                ax.plot([2000,4000,6000],ys,'o-',label=label)
            ax.set_title(f'{split} / right{k-14}');ax.set_xlabel('optimizer step');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Identical successful-demo observations / fixed per-anchor seeds; not closed-loop success')
    fig.tight_layout();fig.savefig(Path(first['root'])/'training_trend.png',dpi=150);plt.close(fig)
    print(json.dumps(dict(status='DONE',models=len(values),forwards=1000,input_equality=True,
        output=str(output),paired_episode_trend=trend)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();compare(args.protocol,args.output)


if __name__=='__main__':main()
