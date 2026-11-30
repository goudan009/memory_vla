"""Identical native reconstructed scene for certification and diagnostic policy.

This is not an official public-test instance or a legacy serialized-state
conversion. Both jobs reconstruct the recorded raw scene using post2.
"""
import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path


def digest_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def load_raw_scene(request, behavior_root, registry_sha256, behavior_revision):
    import h5py
    import torch
    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.eval.wrappers.default_wrapper import DefaultWrapper
    from omegaconf import OmegaConf
    from benchmarks.b1k2026.data.manifest import digest
    from benchmarks.b1k2026.evaluation.workbench import B1K2026_BEHAVIOR_REVISION
    actual_revision=subprocess.check_output(['git','-C',str(behavior_root),'rev-parse','HEAD'],text=True).strip()
    if actual_revision!=behavior_revision or behavior_revision!=B1K2026_BEHAVIOR_REVISION or digest(request['raw_path'])!=request['raw_sha256']:
        raise ValueError('raw scene or fixed BEHAVIOR identity changed')
    with h5py.File(request['raw_path'],'r') as h5:
        config=json.loads(h5['data'].attrs['config'])
        scene=json.loads(h5['data'].attrs['scene_file'])
        demo=h5['data'][request['raw_group']]
        actions=torch.as_tensor(demo['action'][:])
        state_rows=len(demo['state'])
    if (actions.shape!=(request['source_action_length'],23)
            or state_rows!=len(actions)+1 or not torch.isfinite(actions).all()):
        raise ValueError('unexpected audited raw action/state shape')
    if config['env']['action_frequency']!=30 or config['env']['rendering_frequency']!=30:
        raise ValueError('raw 30Hz control convention changed')
    if len(config['robots'])!=1 or config['task']['activity_name']!='make_microwave_popcorn':
        raise ValueError('raw Task40 single-robot scene required')
    # Only observation presentation is normalized to the native policy profile.
    # Keep the raw physics, action normalization, controller and initial scene.
    profile=OmegaConf.to_container(OmegaConf.load(str(Path(behavior_root)/
        'OmniGibson/omnigibson/eval/r1pro.yaml')),resolve=True)
    camera_roles=profile['eval']['camera_sensor_names']
    camera_spec=DefaultWrapper.camera_spec()
    robot_config=config['robots'][0]
    robot_config['obs_modalities']=['proprio',*camera_spec['modalities']]
    robot_config['proprio_obs']=profile['proprio_obs']
    sensors=robot_config.setdefault('sensor_config',{})
    for role,sensor in camera_roles.items():
        link=sensor.split(':',1)[1]
        height,width=camera_spec['resolution'][role]
        sensors.setdefault(link,{}).setdefault('sensor_kwargs',{}).update(
            image_height=height,image_width=width)
    config['scene']['scene_file']=scene
    config['objects']=[]
    config['env'].update(automatic_reset=False,num_envs=1)
    if config['task']['type']=='BehaviorTask':
        config['task']['online_object_sampling']=False
        config['task']['use_presampled_robot_pose']=False
    assets=Path(os.environ['OMNIGIBSON_DATA_PATH'])
    versions={name:(assets/name/'VERSION').read_text().strip() for name in
              ('behavior-1k-assets','omnigibson-robot-assets')}
    if not all(versions.values()):
        raise ValueError('actual target asset version required')
    identity=dict(behavior_revision=behavior_revision,omnigibson_version='3.9.3-post2',
        asset_revision=digest_json(versions),scene_sha256=digest_json(scene),
        controller_sha256=digest_json(config),registry_sha256=registry_sha256)
    gm.HEADLESS=True
    gm.USE_GPU_DYNAMICS=False
    gm.ENABLE_TRANSITION_RULES=True
    gm.RENDER_VIEWER_CAMERA=False
    env=og.Environment(configs=copy.deepcopy(config))
    if env.num_envs!=1 or len(env.robots[0])!=1:
        raise ValueError('one native robot required')
    robot=env.robots[0][0]
    if robot.action_dim!=23 or robot.grasping_mode!='assisted':
        raise ValueError('native R1Pro action/grasp contract changed')
    proprio,_=robot.get_proprioception()
    if tuple(proprio.shape)!=(61,):
        raise ValueError('native policy proprioception is not 61d')
    roles={role:robot.name+':'+sensor.split(':',1)[1] for role,sensor in camera_roles.items()}
    env._eval_robot_config={'camera_sensor_names':roles}
    return DefaultWrapper(env),robot,identity,actions,roles
