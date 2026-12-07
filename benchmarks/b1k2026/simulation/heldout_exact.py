"""Bounded exact-HDF boundary capture through the existing official wrapper.

Local audited provenance is explicit: no claim that a remote manifest was
verified. Existing 8180 capture/certification code and evidence are unchanged.
"""
import importlib.util
import json
from pathlib import Path

from benchmarks.b1k2026.data.manifest import digest


def local_source(project, row):
    project = Path(project)
    from benchmarks.b1k2026.evaluation.snapshot_requests import requests
    registry_path = project/'outputs/b1k2026_stage_registry/task040.json'
    registry = json.loads(registry_path.read_text())
    selected = requests(registry, [row['source_episode_id']])['requests']
    if row not in selected or row['occurrence_id'] != 'skill_3':
        raise ValueError('explicit audited held-out source required')
    path = Path(row['raw_path'])
    if path.is_symlink() or digest(path) != row['raw_sha256']:
        raise ValueError('audited HDF5 bytes changed')
    return dict(path=str(path), sha256=row['raw_sha256'], bytes=path.stat().st_size,
        same_as_audited_raw=True, provenance='local-audited-validation-hdf5',
        remote_official_identity_verified=False, registry_sha256=digest(registry_path),
        source_episode_id=row['source_episode_id'], raw_episode_id=row['raw_episode_id'])


def validate_boundaries(rows, transitions, action_count):
    if len(rows) != 1 or rows[0]['occurrence_id'] != 'skill_3':
        raise ValueError('exact capture is limited to one original grasp stage')
    start, end = (rows[0][k] for k in ('start_action_index', 'end_action_index_exclusive'))
    if not 0 < start < end < action_count:
        raise ValueError('valid recorded before-action boundaries required')
    if any(int(frame) <= end and any(changes[k][op]
            for k in ('systems', 'objects') for op in ('add', 'remove'))
            for frame, changes in transitions.items()):
        raise ValueError('recorded topology transition requires sequential official playback')
    return start, end


def capture(spec, output, write):
    """Initialize with official playback; load only two exact recorded frames.

    The official initial lifecycle aligns serialized state schemas and applies
    init_metadata. No controller actions are replayed to reach the start.
    Fresh normal-dynamics certification remains mandatory afterwards.
    """
    import h5py
    import torch
    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.envs import HDF5PlaybackWrapper
    from omnigibson.eval.utils.eval_utils import PROPRIOCEPTION_INDICES
    from .official_raw import matching_group
    from .official_replay import EndProbe, capture_rgb, pose_inventory, scene_bindings
    from .semantic_trace import physical_observation
    rows = spec['requests']['requests']
    row = rows[0]
    source = local_source(Path(__file__).resolve().parents[3], row)
    if source != spec['official_source']:
        raise ValueError('local audited source changed after preview')
    group = matching_group(source['path'], row['raw_path'], row['raw_group'])
    with h5py.File(source['path'], 'r') as f:
        demo = f['data'][group]
        start, end = validate_boundaries(rows, json.loads(demo.attrs['transitions']), len(demo['action']))
        frames = {i: torch.as_tensor(demo['state'][i, :int(demo['state_size'][i])])
                  for i in (start, end)}
    script = Path(spec['behavior_root'])/'OmniGibson/scripts/learning/replay_obs.py'
    module_spec = importlib.util.spec_from_file_location('b1k_exact_replay_reference', script)
    official = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(official)
    task = official._get_task_name_from_task_id(40)
    scene = official._load_challenge_available_tasks()[task][0]['scene_model']
    full = official._find_full_scene_file(task, scene)
    rooms = official._load_room_instances(task)
    gm.ENABLE_TRANSITION_RULES = False
    gm.VISUAL_ONLY = False
    target = output.parent/'official-boundary-capture.hdf5'
    report = dict(mode='official_state_capture', passed=False, execution_verified=False,
        physical_equivalence_verified=False, official_source=source, matched_group=group,
        source_episode_id=row['source_episode_id'], registry_sha256=spec['registry_sha256'],
        upstream_script_sha256=digest(script), full_scene_sha256=digest(full),
        room_instances=rooms, include_contacts=True, include_robot_control=True,
        source_sha256=spec['source_sha256'], frames={}, snapshots={},
        capture_method='official-initial-lifecycle-then-recorded-boundaries',
        prefix_control_actions=0, remote_official_identity_verified=False)
    write(output, report)
    env = HDF5PlaybackWrapper.create_from_hdf5(input_path=source['path'], output_path=str(target),
        full_scene_file=full, load_room_instances=rooms, robot_obs_modalities=['proprio', 'rgb'],
        robot_proprio_keys=list(PROPRIOCEPTION_INDICES['R1Pro'].keys()),
        robot_sensor_config={'VisionSensor': {'sensor_kwargs': {'image_height': 224, 'image_width': 224}},
            'zed_link:Camera:0': {'sensor_kwargs': {'horizontal_aperture': 40.0, 'image_height': 224, 'image_width': 224}}},
        include_contacts=True, include_robot_control=True, n_render_iterations=1,
        include_task=True, overwrite=False, flush_every_n_traj=1, flush_every_n_steps=0)
    env.load_observation_space()
    calls = 0
    def initialized():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise EndProbe()
    try:
        env.playback_episode(episode_id=int(group.split('_')[1]), record_data=False,
                             post_state_update_callback=initialized)
    except EndProbe:
        pass
    if calls != 2 or env.current_episode_step_count != 0:
        raise ValueError('official initialization callback contract changed')
    for frame, state in frames.items():
        # Serialized macro-particle state stores counts, not particle IDs.
        # Seeking from an initial scene with more particles otherwise leaves
        # IDs with a gap: the captured next-ID counter cannot roundtrip in a
        # fresh scene. Use the same public reset lifecycle as native restore;
        # load_state then restores all recorded particle poses/velocities.
        for system in tuple(env.scene.active_systems.values()):
            system.reset()
        og.sim.load_state(state.to(og.sim.device), serialized=True)
        for obj in env.scene.objects:
            obj.clear_states_cache()
        trace = physical_observation(env, frame)
        trace['rgb_files'] = capture_rgb(env, output.parent, frame)
        report['frames'][str(frame)] = trace
        if frame == start:
            path = output.parent/'candidate-skill_3.scene.json'
            og.sim.save(json_paths=[str(path)])
            report['snapshots']['skill_3'] = dict(request=row, path=path.name,
                sha256=digest(path), bindings=scene_bindings(env.scene, env.task),
                pose_inventory=pose_inventory(env.scene, env.robots[0][0]),
                truth=trace['truth'], restore_verified=False)
        write(output, report)
    report.update(passed=True, callback_count=calls, last_frame_loaded=end,
        reason='exact local HDF boundaries captured; fresh native certification still required')
    write(output, report)
    return 0
