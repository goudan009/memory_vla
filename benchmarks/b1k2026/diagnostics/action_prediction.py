"""Capture native N1.7 action boundaries on frozen demonstration observations.

Executed only by the shared BenchmarkManager/benchmark_worker lifecycle.
The observer calls each model exactly once per sample and never supplies labels
to get_action (which would enable RTC). No model or processor config overrides.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from unittest.mock import patch

KIND = 'b1k2026_action_diagnostic'
UPSTREAM = Path('/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9')
PYTHON = UPSTREAM / '.venv/bin/python'
SOURCE = 'benchmarks/b1k2026/diagnostics/action_prediction.py'
GROUPS = [('base', 3), ('torso', 4), ('left_arm', 7), ('left_gripper', 1),
          ('right_arm', 7), ('right_gripper', 1)]
PROTOCOL = 'n17-native-startup-action-boundaries-v1'


def sha(path):
    from benchmarks.b1k2026.data.manifest import digest
    return digest(path)


def write(path, value):
    from workbench.jobs.benchmarks import atomic_json
    atomic_json(path, value)


def prepare(manager, request):
    from workbench.jobs.benchmarks import local_gpus
    if set(request) != {'kind', 'gpu', 'notes', 'spec'} or request['kind'] != KIND:
        raise ValueError('explicit diagnostic request required')
    spec = request['spec']
    if spec['protocol'] != PROTOCOL or not 0 < len(spec['samples']) <= 200:
        raise ValueError('unexpected protocol or sample budget')
    if len({(r['split'], r['episode'], r['frame']) for r in spec['samples']}) != len(spec['samples']):
        raise ValueError('duplicate sample')
    for model in spec['models']:
        checkpoint = Path(model['checkpoint']).resolve(strict=True)
        output = Path(model['output']).resolve(strict=True)
        if output.name != 'action_prediction' or output.parent.name != 'diagnostics':
            raise ValueError('output must be a resource-allocated diagnostic directory')
        if any(output.iterdir()):
            raise ValueError('diagnostic output exists; inspect it before any new submission')
        if not (checkpoint / 'processor_config.json').is_file():
            raise ValueError('exact native root processor required')
    gpu = next(g for g in local_gpus() if g['index'] == request['gpu'])
    argv = [str(PYTHON), '-m', 'benchmarks.b1k2026.diagnostics.action_prediction',
            '--spec', '{run}/action-spec.json', '--output', '{run}/action-diagnostic.json']
    return dict(config=dict(kind=KIND, benchmark='b1k2026', category='engineering',
                    gpu=request['gpu'], notes=request['notes'], protocol=PROTOCOL,
                    models=[m['label'] for m in spec['models']], samples=len(spec['samples']),
                    agent_plan={'version':'v016','node':'forward'}),
        title='B1K2026 · 原生动作越限定位', gpu=gpu, required_free_mb=20000,
        ready=gpu['free_mb'] >= 20000, source_files=[SOURCE],
        stages=[dict(name='同观测原生动作分层采集', argv=argv, report='action-diagnostic.json',
                     spec_file='action-spec.json', spec=spec)], commands=[argv],
        environment=dict(PYTHONPATH=os.pathsep.join((str(manager.root),str(manager.root/'src'),str(UPSTREAM))),
            HF_HUB_CACHE='/nvme3/models/.hf-cache/hub', GROOT_HF_LOCAL_FIRST='1', GROOT_PATCH_MISTRAL='1'))


def metrics(pred, human, raw, limits):
    import numpy as np
    rows = []
    for i, (group, dim) in enumerate(GROUPS):
        offset = sum(d for _,d in GROUPS[:i])
        for j in range(dim):
            k = offset+j
            p, h = pred[...,k], human[...,k]
            e = p-h
            row = dict(action_index=k, joint=group+str(j+1), unit='rad' if group in
                ('torso','left_arm','right_arm') else 'controller_input', count=int(e.size),
                mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e*e).mean())),
                bias=float(e.mean()), max_abs_error=float(np.abs(e).max()),
                raw_outside_normalized_fraction=float((np.abs(raw[:,:16,k])>1).mean()),
                prediction_step_mae=float(np.abs(np.diff(p,axis=1)).mean()),
                human_step_mae=float(np.abs(np.diff(h,axis=1)).mean()),
                prediction_second_difference_mae=float(np.abs(np.diff(p,n=2,axis=1)).mean()),
                human_second_difference_mae=float(np.abs(np.diff(h,n=2,axis=1)).mean()))
            if str(k) in limits:
                lo, hi = limits[str(k)]
                row.update(limit_min=lo,limit_max=hi,
                    outside_fraction=float(((p<lo-1e-4)|(p>hi+1e-4)).mean()),
                    human_outside_fraction=float(((h<lo-1e-4)|(h>hi+1e-4)).mean()),
                    outside_exact_fraction=float(((p<lo)|(p>hi)).mean()),
                    max_violation=float(np.maximum(np.maximum(lo-p,p-hi),0).max()))
            rows.append(row)
    return rows


def run(spec, output):
    import gc
    import numpy as np
    sys.path.insert(0,str(UPSTREAM))
    import torch
    from gr00t.eval.eval_b1k_wrapper import load_modality_config, resize_with_pad
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.data.types import EmbodimentTag
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.utils import unnormalize_values_minmax
    from benchmarks.b1k2026.contracts import checkpoint_digest
    load_modality_config(str(UPSTREAM/'examples/b1k/r1pro.py'))
    tag = EmbodimentTag.NEW_EMBODIMENT
    start = time.monotonic()
    reports = []
    for model_spec in spec['models']:
        root = Path(model_spec['output'])
        actual_sha = checkpoint_digest(model_spec['checkpoint'])
        if actual_sha != model_spec['checkpoint_sha256']:
            raise ValueError('checkpoint identity changed')
        write(root/'spec.json',spec)
        write(root/'model.json',dict(model_spec,workbench_job_id=output.parent.name,
            source_sha256=sha(Path(__file__)),checkpoint_actual_sha256=actual_sha))
        for name in ('processor_config.json','statistics.json','config.json','embodiment_id.json'):
            source=Path(model_spec['checkpoint'])/name
            if source.is_file(): shutil.copyfile(source,root/name)
        policy=Gr00tPolicy(tag,model_spec['checkpoint'],device='cuda:0')
        mods=policy.modality_configs
        if list(mods['action'].modality_keys) != [k for k,_ in GROUPS] or list(mods['action'].delta_indices)!=list(range(16)):
            raise ValueError('action layout changed')
        sap=policy.processor.state_action_processor
        params=sap.norm_params[tag.value]['action']
        effective={key:{k:np.asarray(v).tolist() for k,v in p.items()} for key,p in params.items()}
        write(root/'effective_normalization.json',effective)
        write(root/'runtime.json',dict(model_class=type(policy.model).__name__,
            processor_class=type(policy.processor).__name__, processor_training=policy.processor.training,
            model_training=policy.model.training, inference_steps=policy.model.config.num_inference_timesteps,
            model_horizon=policy.model.config.action_horizon, dtype=str(next(policy.model.parameters()).dtype),
            rtc=False, strict=policy.strict, use_relative_action=sap.use_relative_action,
            use_percentiles=sap.use_percentiles, clip_outliers=sap.clip_outliers,
            image_wrapper_resize=[224,224],torch_version=torch.__version__))
        captured={}
        native_get=policy.model.get_action
        def capture(*args,**kwargs):
            result=native_get(*args,**kwargs)
            captured['raw']=result['action_pred'].detach().float().cpu().numpy().copy()
            return result
        sample_rows=[]; arrays={k:[] for k in ('raw_chunk','denormalized','absolute','human','state','roundtrip')}
        for split in ('train','validation'):
            loader=LeRobotEpisodeLoader(spec['views'][split],mods,video_backend='torchcodec')
            ordinal={int(e['episode_index']):i for i,e in enumerate(loader.episodes_metadata)}
            episodes=sorted({r['episode'] for r in spec['samples'] if r['split']==split})
            for eid in episodes:
                rows=[r for r in spec['samples'] if r['split']==split and r['episode']==eid]
                data=loader.load_episode(ordinal[eid],needed_video_indices={r['frame'] for r in rows})
                for row in rows:
                    vla=extract_step_data(data,row['frame'],mods,tag,False)
                    random.seed(row['seed']);np.random.seed(row['seed']);torch.manual_seed(row['seed']);torch.cuda.manual_seed_all(row['seed'])
                    # Match B1KPolicyWrapper.process_input including its 224px padding.
                    video={k:resize_with_pad(np.asarray(v),224,224)[None] for k,v in vla.images.items()}
                    state={k:np.asarray(v,dtype=np.float32)[None] for k,v in vla.states.items()}
                    observation=dict(video=video,state=state,language={mods['language'].modality_keys[0]:[[vla.text]]})
                    observation_digest=hashlib.sha256()
                    saved_observation={}
                    for kind,groups in (('video',video),('state',state)):
                        for key in sorted(groups):
                            value=np.ascontiguousarray(groups[key]);observation_digest.update((kind+'.'+key).encode());observation_digest.update(value.tobytes())
                            saved_observation[kind+'_'+key]=value
                    observation_digest.update(vla.text.encode())
                    # Observe RNG without changing draws; verifies identical initial noise.
                    original_randn=torch.randn
                    noises=[]
                    def observe_noise(*args,**kwargs):
                        value=original_randn(*args,**kwargs)
                        noises.append(hashlib.sha256(value.detach().float().cpu().numpy().tobytes()).hexdigest())
                        return value
                    with patch.object(policy.model,'get_action',side_effect=capture), patch.object(torch,'randn',side_effect=observe_noise):
                        absolute,_=policy.get_action(observation)
                    raw=captured['raw'];denormalized=[];manual=[]
                    offset=0
                    for key,dim in GROUPS:
                        value=unnormalize_values_minmax(raw[:,:16,offset:offset+dim],params[key])
                        denormalized.append(value)
                        reference=state[key][:,-1:, :] if key in ('torso','left_arm','right_arm') else 0
                        manual.append(value+reference)
                        offset+=dim
                    concatenate=lambda x:np.concatenate(x,axis=-1)
                    denormalized=concatenate(denormalized)
                    abs_array=concatenate([absolute[k] for k,_ in GROUPS])
                    human=concatenate([np.asarray(vla.actions[k])[None] for k,_ in GROUPS])
                    roundtrip=sap.unapply_action(sap.apply_action({k:np.asarray(vla.actions[k]).copy() for k,_ in GROUPS},tag.value,
                        state={k:np.asarray(v) for k,v in vla.states.items()}),tag.value,
                        state={k:np.asarray(v) for k,v in vla.states.items()})
                    roundtrip=concatenate([roundtrip[k][None] for k,_ in GROUPS])
                    formula_error=float(np.abs(concatenate(manual)-abs_array).max())
                    if formula_error>1e-5 or not np.isfinite(raw).all(): raise ValueError('native decode differs from audited formula')
                    sample_rows.append(dict(row,text=vla.text,observation_sha256=observation_digest.hexdigest(),
                        noise_sha256=noises,formula_max_error=formula_error,
                        target_roundtrip_max_error=float(np.abs(roundtrip-human).max())))
                    arrays['raw_chunk'].append(raw[0]);arrays['denormalized'].append(denormalized[0]);arrays['absolute'].append(abs_array[0]);arrays['human'].append(human[0]);arrays['roundtrip'].append(roundtrip[0])
                    arrays['state'].append(concatenate([state[k] for k in mods['state'].modality_keys])[0,-1])
                    np.savez_compressed(root/f"sample_{split}_{eid}_{row['frame']}.npz",raw_chunk=raw,denormalized=denormalized,
                        absolute=abs_array,human=human,roundtrip=roundtrip,**saved_observation)
                    write(root/'samples.json',sample_rows)
                    print(json.dumps(dict(step=len(sample_rows),steps=len(spec['samples']),model=model_spec['label'],episode=eid,frame=row['frame'])),flush=True)
        arrays={k:np.stack(v) for k,v in arrays.items()}
        np.savez_compressed(root/'actions.npz',**arrays)
        summary={}
        for split in ('train','validation'):
            selected=np.array([r['split']==split for r in sample_rows])
            summary[split]=metrics(arrays['absolute'][selected],arrays['human'][selected],arrays['raw_chunk'][selected],spec['limits'])
        write(root/'joint_statistics.json',summary)
        with (root/'joint_statistics.csv').open('w',newline='') as stream:
            fields=['split',*sorted({k for rows in summary.values() for r in rows for k in r})]
            writer=csv.DictWriter(stream,fields);writer.writeheader()
            for split,rows in summary.items(): writer.writerows(dict(split=split,**r) for r in rows)
        write(root/'summary.json',dict(passed=True,model=model_spec['label'],samples=len(sample_rows),
            workbench_job_id=output.parent.name,checkpoint_sha256=actual_sha,statistics=summary,
            elapsed_seconds=time.monotonic()-start))
        reports.append(dict(label=model_spec['label'],output=str(root),samples=len(sample_rows)))
        del policy,native_get,sap,params,capture
        gc.collect();torch.cuda.empty_cache()
    write(output,dict(passed=True,protocol=PROTOCOL,models=reports,elapsed_seconds=time.monotonic()-start))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.spec.read_text()),args.output)


if __name__=='__main__': main()
