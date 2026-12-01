"""Archive CPU-only training/serving normalization evidence for captured actions."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from benchmarks.b1k2026.diagnostics.action_prediction import UPSTREAM
from benchmarks.b1k2026.diagnostics.analyze_action_prediction import save, sha, manifest


def numeric_difference(a, b, prefix=''):
    differences = {}
    if isinstance(a, dict):
        if set(a) != set(b):
            differences[prefix+'.keys'] = dict(left=sorted(a), right=sorted(b))
        for k in set(a) & set(b):
            differences.update(numeric_difference(a[k], b[k], prefix+'.'+k))
    else:
        left, right = np.asarray(a), np.asarray(b)
        if left.shape != right.shape:
            differences[prefix] = dict(left_shape=list(left.shape), right_shape=list(right.shape))
        elif left.size:
            delta = float(np.max(np.abs(left.astype(float)-right.astype(float))))
            if delta > 1e-12:
                differences[prefix] = delta
    return differences


def audit(root):
    sys.path.insert(0, str(UPSTREAM))
    from gr00t.eval.eval_b1k_wrapper import load_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    spec = json.loads((root/'spec.json').read_text())
    model = json.loads((root/'model.json').read_text())
    label = json.loads((root/'summary.json').read_text())['model']
    checkpoint = next(m['checkpoint'] for m in spec['models'] if m['label']==label)
    checkpoint = Path(checkpoint)
    result = dict(label=label, checkpoint=str(checkpoint),
        processor_path=str(checkpoint), hashes={name:sha(checkpoint/name) for name in
            ('processor_config.json','statistics.json','config.json')},
        conversion=dict(relative_groups=['torso','left_arm','right_arm'],
            reference='same last raw current state for every horizon; no cumulative sum',
            formula='absolute = current_state + ((clip(network_z,-1,1)+1)/2)*(relative_max-relative_min)+relative_min',
            relative_range='horizon-specific min/max; relative_action overrides percentile selection',
            absolute_groups=['base','left_gripper','right_gripper'],
            physical_limit_clip='later JointController; normalized clipping is not a physical limit constraint'))
    source_paths=['gr00t/policy/gr00t_policy.py','gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py',
        'gr00t/data/state_action/state_action_processor.py','gr00t/data/state_action/action_chunking.py',
        'gr00t/data/utils.py','gr00t/eval/eval_b1k_wrapper.py','examples/b1k/r1pro.py','examples/b1k/r1pro.json']
    result['upstream_source_sha256']={name:sha(UPSTREAM/name) for name in source_paths}
    if label.startswith('train'):
        training_root=checkpoint.parents[1]
        job=json.loads((training_root/'job.json').read_text())
        result['training']={k:job[k] for k in ('run_id','source_revision','adapter_root','adapter_source_sha256',
            'data_manifest_sha256','recipe_sha256','batch')}
        result['training']['request']={k:v for k,v in job['request'].items() if k!='stage_context'}
        native=training_root/'native/processor'
        result['native_training_processor_hashes']={name:sha(native/name) for name in ('processor_config.json','statistics.json')}
        assert all(result['hashes'][k]==v for k,v in result['native_training_processor_hashes'].items())
        snapshot_worker=Path(job['adapter_root'])/'benchmarks/b1k2026/training/worker.py'
        result['training_worker_hash_verified']=sha(snapshot_worker)==job['adapter_source_sha256']['benchmarks/b1k2026/training/worker.py']
        assert result['training_worker_hash_verified']
        result['training_relative_setting']=[dict(line=i,text=line.strip()) for i,line in enumerate(snapshot_worker.read_text().splitlines(),1) if 'use_relative_action' in line]
        base=Path(job['request']['base_checkpoint'])
        result['base_has_new_embodiment']='new_embodiment' in json.loads((base/'statistics.json').read_text())
        assert not result['base_has_new_embodiment']
        # Uses existing metadata only; does not recalculate statistics or decode demonstration video.
        if EmbodimentTag.NEW_EMBODIMENT.value not in MODALITY_CONFIGS:
            load_modality_config(str(UPSTREAM/'examples/b1k/r1pro.py'))
        loader=LeRobotEpisodeLoader(spec['views']['train'],MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value],video_backend='torchcodec')
        dataset=loader.get_dataset_statistics()
        saved=json.loads((checkpoint/'statistics.json').read_text())['new_embodiment']
        differences=numeric_difference(dataset,saved)
        result['training_metadata_statistics_differences']=differences
        # Single-dataset merge can perturb std only through floating point arithmetic.
        assert all(isinstance(v,float) and v<1e-6 for v in differences.values()), differences
        result['metadata_sha256']={name:sha(Path(spec['views']['train'])/'meta'/name) for name in
            ('stats.json','relative_stats.json','modality.json')}
        for name in ('effective_config.yaml','sampling_summary.json','runtime_environment.json'):
            if (training_root/name).exists():
                shutil.copyfile(training_root/name,root/('training_'+name))
        services=Path('/nvme3/projects/memory_vla/outputs/shared/web_launch/native_inference_jobs.json')
        result['existing_serving_records']=[]
        if services.exists():
            for j in json.loads(services.read_text()):
                s=j.get('serve_spec',{})
                if s.get('checkpoint',{}).get('path')!=str(checkpoint):continue
                result['existing_serving_records'].append(dict(pid=j.get('pid'),
                    **{k:s.get(k) for k in ('checkpoint','checkpoint_sha256','source','argv','control_mode','rtc','port','gpu_index','env','language')}))
    else:
        result['official_scope']='Radio-task-specific 150k; Task40 observations are cross-task reference; original training statistics provenance unavailable'
    save(root/'conversion_audit.json',result)
    manifest(root)
    print(json.dumps(dict(label=label,hashes=result['hashes'],
        metadata_differences=result.get('training_metadata_statistics_differences'),
        serving_records=len(result.get('existing_serving_records',[])))),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('roots',type=Path,nargs='+');args=parser.parse_args()
    for root in args.roots:audit(root)


if __name__=='__main__':main()
