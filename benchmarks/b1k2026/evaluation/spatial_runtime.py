"""Opt-in, bounded real serving observer; never enabled for ordinary serving."""
import hashlib
import json
from pathlib import Path
import random
import time
import copy

import numpy as np

KEY = '__spatial_diagnostic__'


def observation_sha(obs):
    h = hashlib.sha256()
    for key in sorted(obs):
        a = np.ascontiguousarray(obs[key])
        h.update(key.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def install_observer(wrapper, output, checkpoint_sha):
    """Observe first wrapper decision; preserve the actual native call count."""
    import torch
    from .spatial_diagnostics import capture_spatial, capture_image_layout, save_capture
    original = wrapper.act
    used = False

    def act(incoming):
        nonlocal used
        obs = dict(incoming)
        identity = obs.pop(KEY, None)
        if identity is None:
            raise ValueError('diagnostic service accepts explicit bounded diagnostic requests only')
        if used or identity.get('source_episode_id') not in (8187, 8182, 8188):
            raise ValueError('only first decision of the three preselected sources is allowed')
        used = True
        unit = identity.get('unit_id', '')
        if not unit or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in unit):
            raise ValueError('invalid real unit identity')
        attempt = identity.get('capture_job','')
        if not attempt or any(c not in '0123456789-abcdef' for c in attempt):
            raise ValueError('actual diagnostic job identity required')
        root = Path(output) / unit / attempt
        root.mkdir(parents=True, exist_ok=False)
        base_identity = dict(identity, checkpoint_sha256=checkpoint_sha,
                             observation_sha256=observation_sha(obs))
        np.savez_compressed(root/'raw_observation.npz', **obs)
        signatures=[]
        noises=[]
        native_randn=torch.randn
        def observe_randn(*args,**kwargs):
            result=native_randn(*args,**kwargs)
            noises.append(hashlib.sha256(result.detach().float().cpu().numpy().tobytes()).hexdigest())
            return result
        torch.randn=observe_randn
        def fingerprint(value):
            if isinstance(value,torch.Tensor):
                arr=value.detach().float().cpu().numpy() if value.is_floating_point() else value.detach().cpu().numpy()
                return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(arr.tobytes()).hexdigest())
            if isinstance(value,dict) or hasattr(value,'items'):
                return {k:fingerprint(v) for k,v in value.items()}
            return str(type(value))
        raw_model_get=wrapper.policy.model.get_action
        def sign_model(*args,**kwargs):
            signatures.append(fingerprint(kwargs if kwargs else args[0]))
            return raw_model_get(*args,**kwargs)
        wrapper.policy.model.get_action=sign_model
        def rng():
            return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
        def restore(state):
            random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])
        # Processor may initialize caches on its first real sample. Warm the
        # unmodified path, then compare two ordinary calls before any hooks.
        original(copy.deepcopy(obs)); wrapper.reset()
        initial = rng()
        torch.cuda.synchronize(); start = time.perf_counter()
        normal = original(copy.deepcopy(obs)).clone()
        torch.cuda.synchronize(); normal_seconds = time.perf_counter()-start
        after = rng()
        wrapper.reset(); restore(initial)
        ordinary_repeat = original(copy.deepcopy(obs)).clone()
        ordinary_repeat_error = float((normal.float()-ordinary_repeat.float()).abs().max())
        wrapper.reset(); restore(initial)
        policy = wrapper.policy
        adapter = policy.model.action_head.kinematic_spatial
        if adapter is None or adapter.training:
            raise ValueError('actual trained eval adapter required')
        provider = policy.processor.geometry_provider
        nodes = [str(kind)+':'+str(name) for kind,name in provider.nodes]+['global']
        native_get = policy.get_action
        calls = []
        def observed_get(*args, **kwargs):
            with capture_spatial(adapter) as trace, capture_image_layout() as layouts:
                result = native_get(*args, **kwargs)
            index = len(calls)
            decision = dict(base_identity, decision_id='restore-first-native-call-'+str(index))
            capture_sha = save_capture(root/('call'+str(index)+'.npz'), trace, layouts,
                                       identity=decision, node_names=nodes)
            summary = summarize(root, index, trace, layouts, obs, wrapper)
            calls.append(dict(summary, capture_sha256=capture_sha))
            return result
        policy.get_action = observed_get
        try:
            torch.cuda.synchronize(); start = time.perf_counter()
            traced = original(copy.deepcopy(obs)).clone()
            torch.cuda.synchronize(); trace_seconds = time.perf_counter()-start
            post_trace = rng()
        finally:
            policy.get_action = native_get
            policy.model.get_action=raw_model_get
            torch.randn=native_randn
        error = float((normal.float()-traced.float()).abs().max())
        equal = bool(torch.equal(normal, traced))
        repeat_trace_error=float((ordinary_repeat.float()-traced.float()).abs().max())
        inputs_equal=all(s==signatures[0] for s in signatures[1:])
        noises_equal=len(noises)==4 and len(set(noises[1:]))==1
        # Native BF16 can itself differ between ordinary same-input calls.
        # Explicit diagnostic bound: half of one BF16 ULP at magnitude 1;
        # report all physical channels, do not claim bitwise equality.
        atol=2**-8
        numerical_equal=(max(error,repeat_trace_error,ordinary_repeat_error)<=atol)
        rng_equal = torch.equal(after[2], post_trace[2]) and all(torch.equal(a,b) for a,b in zip(after[3], post_trace[3]))
        np.savez_compressed(root/'physical_actions.npz', normal=normal.cpu().numpy(), ordinary_repeat=ordinary_repeat.cpu().numpy(), traced=traced.cpu().numpy())
        receipt = dict(identity=base_identity, node_names=nodes, calls=calls,
            physical_action_shape=list(traced.shape), physical_action_max_abs_error=error,
            physical_actions_bitwise_equal=equal, torch_rng_equal=rng_equal,
            ordinary_repeat_max_abs_error=ordinary_repeat_error,
            repeat_trace_max_abs_error=repeat_trace_error,
            deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
            physical_bf16_absolute_tolerance=atol, physical_actions_within_bf16_tolerance=numerical_equal,
            actual_native_inputs_identical=inputs_equal, actual_initial_noises_identical=noises_equal,
            native_input_signatures=signatures,
            initial_noise_sha256=noises,
            normal_seconds=normal_seconds, trace_seconds=trace_seconds,
            overhead_ratio=trace_seconds/normal_seconds, target_mask_available=False,
            note='Native call count is len(calls); temporal_ensemble first act was observed to call once. Timing includes synchronous artifact/PNG export, not steady-state latency.')
        (root/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        if not equal or not inputs_equal or not noises_equal or not rng_equal or not torch.isfinite(traced).all() or traced.shape[-1]!=23:
            raise ValueError('trace changed physical actions or torch RNG; see actual receipt')
        print(json.dumps(dict(spatial_diagnostic=str(root), physical_action_max_abs_error=error)), flush=True)
        return traced
    wrapper.act = act


def raw_rgb(value):
    """Read one actual wire RGB; simulator wire includes its env batch axis."""
    rgb=np.asarray(value)
    if rgb.ndim==4 and rgb.shape[0]==1:
        rgb=rgb[0]
    if rgb.ndim!=3 or rgb.shape[-1] not in (3,4):
        raise ValueError('diagnostic requires a single actual RGB/RGBA image')
    return rgb[...,:3]


def summarize(root, index, trace, layouts, obs, wrapper):
    import cv2
    from .spatial_diagnostics import camera_attention
    weights = trace['attention']['fused_weight'].mean(axis=1)[0]
    # One scale across every camera and body node, never camera-wise normalized.
    vmax = float(weights.max())
    camera_rows = []
    provider = wrapper.policy.processor.geometry_provider
    node_names = [str(kind)+':'+str(name) for kind,name in provider.nodes]+['global']
    for ni, name in enumerate(node_names):
        for view in layouts[0]:
            heat, visible, summary = camera_attention(weights[ni], view)
            camera_rows.append(dict(node=name, camera=view['name'], **summary))
            # Exact wrapper camera-key mapping; no inferred RGB order.
            rgbkey = wrapper.robot_obs['observation'][view['name']]
            rgb = raw_rgb(obs[rgbkey])
            if tuple(rgb.shape[:2]) != tuple(heat.shape):
                raise ValueError('raw original image and captured inverse mapping dimensions disagree')
            color = cv2.applyColorMap(np.uint8(np.clip(heat/max(vmax,1e-30),0,1)*255), cv2.COLORMAP_INFERNO)[...,::-1]
            overlay = rgb.copy()
            overlay[visible] = (.55*rgb[visible]+.45*color[visible]).astype(np.uint8)
            safe = name.replace(':','-').replace('/','-')
            cv2.imwrite(str(root/f'call{index}-{safe}-{view["name"]}.png'), overlay[...,::-1])
    groups = [('base',3),('torso',4),('left_arm',7),('left_gripper',1),('right_arm',7),('right_gripper',1)]
    residual = []
    for flow in trace['flow']:
        offset=0; row=dict(time=np.asarray(flow['time']).tolist(), groups={})
        for group, width in groups:
            row['groups'][group]={k:float(np.sqrt(np.mean(flow[k][...,offset:offset+width]**2))) for k in ('delta','effective_delta','base_velocity')}
            offset += width
        residual.append(row)
    return dict(context_max_abs_error=trace['attention']['context_max_abs_error'],
        image_tokens=int(trace['attention']['image_mask'].sum()), valid_rays=int(trace['attention']['valid'].sum()),
        active=trace['attention']['active'].tolist(), layouts=layouts, camera_attention=camera_rows,
        shared_heatmap_vmin=0, shared_heatmap_vmax=vmax, residual=residual,
        units='normalized flow; not physical joint velocity')
