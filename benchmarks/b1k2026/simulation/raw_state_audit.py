"""Bounded CPU compatibility audit of held-out raw replay requests.

Presence, dimensions and serialized buffers do not certify physical restore.
This report deliberately cannot be used as a native snapshot receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def inspect_requests(payload, behavior_root, asset_root):
    import h5py
    import numpy as np
    if payload.get('split') != 'validation' or payload.get('execution_verified') is not False:
        raise ValueError('held-out unverified replay requests required')
    groups = {}
    for row in payload['requests']:
        groups.setdefault((row['raw_path'], row['raw_group']), []).append(row)
    results = []
    for (raw_path, group), requests in groups.items():
        sha = digest(raw_path)
        if any(row['raw_sha256'] != sha for row in requests):
            raise ValueError('raw HDF5 hash changed')
        with h5py.File(raw_path, 'r') as stream:
            data = stream['data']
            config = json.loads(data.attrs['config'])
            scene = json.loads(data.attrs['scene_file'])
            demo = data[group]
            count = len(demo['action'])
            sizes = np.asarray(demo['state_size'])
            if (demo['action'].shape != (count, 23) or len(sizes) not in (count, count+1)
                    or demo['state'].shape[0] != len(sizes) or sizes.ndim != 1
                    or np.any(sizes <= 0) or np.any(sizes > demo['state'].shape[1])):
                raise ValueError('invalid raw action/state dimensions')
            for offset in range(0, len(sizes), 128):
                states = np.asarray(demo['state'][offset:offset+128])
                if not np.isfinite(states).all():
                    raise ValueError('nonfinite raw serialized state')
            for row in requests:
                if row['source_action_length'] != count or not 0 <= row['start_action_index'] < row['end_action_index_exclusive'] <= count:
                    raise ValueError('raw stage frame range mismatch')
            if (config['robots'][0]['type'] != 'R1Pro'
                    or config['env']['action_frequency'] != 30
                    or config['env']['physics_frequency'] != 120):
                raise ValueError('unexpected recorded robot/frequency')
            assets = []
            for name, info in scene['objects_info']['init_info'].items():
                args = info['args']
                if info['class_name'] != 'DatasetObject':
                    continue
                category, model = args['category'], args['model']
                path = Path(asset_root)/args.get('dataset_name', 'behavior-1k-assets')/'objects'/category/model/'usd'/(model+'.encrypted.usd')
                assets.append(dict(name=name, path=str(path), present=path.is_file(),
                    file_sha256=digest(path) if path.is_file() else None,
                    recorded_decrypted_file_hash=args.get('expected_file_hash'),
                    decrypted_hash_verified=False))
            results.append(dict(raw_path=raw_path, raw_sha256=sha, raw_group=group,
                source_episode_id=requests[0]['source_episode_id'], actions=count,
                state_rows=len(sizes), state_width=demo['state'].shape[1],
                state_size_min=int(sizes.min()), state_size_max=int(sizes.max()),
                recorded_versions=scene['versions'], recorded_scene=config['scene'],
                recorded_controller_sha256=hashlib.sha256(json.dumps(config['robots'],sort_keys=True).encode()).hexdigest(),
                assets=assets, all_recorded_dataset_assets_present=all(a['present'] for a in assets),
                stage_starts=[dict(stage_id=r['stage_id'], action_index=r['start_action_index'],
                    serialized_state_size=int(sizes[r['start_action_index']])) for r in requests]))
    root = Path(behavior_root)
    relative = ('OmniGibson/omnigibson/envs/data_wrapper.py',
                'OmniGibson/omnigibson/robots/robot.py',
                'OmniGibson/omnigibson/simulator.py')
    return dict(schema_version=1, registry_sha256=payload['registry_sha256'],
        requests=len(payload['requests']), episodes=results,
        target_behavior_revision='a8247a8cc1633fe1ca0cc66aa07243d46c64f155',
        target_omnigibson_version='3.9.3-post2',
        target_source_sha256={p:digest(root/p) for p in relative},
        native_direct_load_verified=False, fallback_replay_verified=False,
        state_frame_convention='unverified_requires_native_replay',
        execution_verified=False,
        required_physical_checks=['legacy initial scene/state compatibility',
            'state-before-action convention', 'native controller and grasp roundtrip',
            'stable physical propagation', 'goal false at entry', 'original remainder success'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('requests', 'behavior-root', 'asset-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('use a new report path')
    report = inspect_requests(json.loads(a.requests.read_text()), a.behavior_root, a.asset_root)
    with a.output.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(dict(output=str(a.output), requests=report['requests'],
                         execution_verified=False)))


if __name__ == '__main__':
    main()
