"""Small CPU-only real-label normalization/wrapper check; no model forward.

Stdout JSON is evidence, not a physical success/restore certificate. Does not
modify inference services or checkpoints. Run with the existing native Python.
"""
import argparse
import hashlib
import json
from pathlib import Path


def run(checkpoint, view):
    import numpy as np
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.types import EmbodimentTag
    from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper, load_modality_config, resize_with_pad
    checkpoint, view = Path(checkpoint), Path(view)
    config_path = checkpoint/'processor_config.json'
    kw = json.loads(config_path.read_text())['processor_kwargs']
    statistics = json.loads((checkpoint/'statistics.json').read_text())
    tag = EmbodimentTag.NEW_EMBODIMENT
    mods = kw['modality_configs'][tag.value]
    flags = {k: kw[k] for k in ('use_percentiles', 'clip_outliers',
        'apply_sincos_state_encoding', 'use_relative_action')}
    processor = StateActionProcessor({tag.value: mods}, {tag.value: statistics[tag.value]}, **flags)
    mods = processor.modality_configs[tag.value]
    load_modality_config('/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/examples/b1k/r1pro.py')
    modality = json.loads((view/'meta/modality.json').read_text())
    loader = LeRobotEpisodeLoader(str(view), mods, video_backend='torchcodec')
    episode = 8180
    ordinal = next(i for i, r in enumerate(loader.episodes_metadata) if int(r['episode_index']) == episode)
    frames = list(range(1377, 1382)) + [1500, 1700]
    data = loader.load_episode(ordinal, needed_video_indices=set(frames))
    group_order = mods['action'].modality_keys
    class Labels:
        normalized = None
        def get_action(self, observation):
            return processor.unapply_action(self.normalized, tag.value, state=observation['state']), {}
    labels = Labels()
    from gr00t.configs.data.embodiment_configs import ROBOT_OBS_CONFIGS
    robot_obs = ROBOT_OBS_CONFIGS[tag.value]
    wrapper = B1KPolicyWrapper(labels, tag, modality, control_mode='temporal_ensemble')
    rows = []
    for frame in frames:
        if frame in (1377, 1500, 1700):
            wrapper.reset()
        sample = extract_step_data(data, frame, mods, tag, False)
        state = {k: np.asarray(v) for k, v in sample.states.items()}
        action = {k: np.asarray(v) for k, v in sample.actions.items()}
        encoded = processor.apply_action(action, tag.value, state=state)
        decoded = processor.unapply_action(encoded, tag.value, state=state)
        labels.normalized = {k: v[None] for k, v in encoded.items()}
        # Populate precisely the groups consumed by the online 61D slicer.
        # Unused proprio fields are not tested by this reconstruction.
        proprio = np.zeros(61, dtype=np.float32)
        for key, values in state.items():
            index = modality['state'][key]
            proprio[index['start']:index['end']] = values[-1]
        obs = {robot_obs['name']+'::proprio': proprio}
        for key, values in sample.images.items():
            obs[robot_obs['observation'][key]] = np.asarray(values)[-1]
        wrapper.text_prompt = sample.text
        online, _ = wrapper.process_input(obs)
        state_error = max(float(np.abs(online['state'][k][0]-v).max()) for k, v in state.items())
        video_equal = {k: bool(np.array_equal(online['video'][k][0],
            resize_with_pad(np.asarray(v), 224, 224))) for k, v in sample.images.items()}
        dispatched = wrapper.act(obs).numpy()
        target = np.concatenate([action[k] for k in group_order], axis=-1)
        reconstructed = np.concatenate([decoded[k] for k in group_order], axis=-1)
        errors = np.abs(reconstructed-target)
        rows.append(dict(episode=episode, frame=frame, action_offsets=mods['action'].delta_indices,
            max_encode_decode_error=float(errors.max()),
            first_action_encode_decode_error=float(errors[0].max()),
            wrapper_dispatched_vs_original_error=float(np.abs(dispatched-target[0]).max()),
            max_error_by_group={k: float(np.abs(decoded[k]-action[k]).max()) for k in group_order},
            normalized_at_clip_bound=sum(int((np.abs(v) >= 1).sum()) for v in encoded.values()),
            state_layout_max_error=state_error, camera_buffers_equal=video_equal,
            prompt=sample.text, dispatched_action=dispatched.tolist(),
            original_action=target[0].tolist()))
    return dict(protocol='n17-real-label-cpu-wrapper-v1', physical_closed_loop=False,
        checkpoint=str(checkpoint), checkpoint_manifest_sha256=hashlib.sha256(
            (checkpoint/'checkpoint_manifest.json').read_bytes()).hexdigest(),
        processor_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        statistics_sha256=hashlib.sha256((checkpoint/'statistics.json').read_bytes()).hexdigest(),
        flags=flags, source_view=str(view), samples=rows,
        observation_time_indices={k: mods[k].delta_indices for k in ('video','state')},
        limitation='training camera buffers remapped through online slicer; no simulator renderer comparison, websocket or physical execution',
        model_forwards=0, gpu_used=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--view', required=True)
    args = p.parse_args()
    print(json.dumps(run(args.checkpoint, args.view), ensure_ascii=False))
