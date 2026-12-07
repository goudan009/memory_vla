"""Explicit V0.1 diagnostic only: residual bypass, paired noise, sparse trace.

No trained source/parameter mutation. lambda=1 returns the original tensor;
lambda=0 returns the unmodified native DiT velocity tensor. Still compute the
adapter to measure its proposed delta; do not conflate this with Train021.
"""
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import random
import time
import uuid

import numpy as np

MODES = ('paired', 'lambda0', 'lambda1')
KEY = '__spatial_diagnostic__'


@contextmanager
def residual_lambda(adapter, value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError('diagnostic residual lambda must be exactly 0 or 1')
    if adapter.training:
        raise ValueError('diagnostic requires eval adapter')
    original = adapter.correct
    existed = 'correct' in adapter.__dict__
    previous = adapter.__dict__.get('correct')
    def correct(**kwargs):
        corrected = original(**kwargs)
        return corrected if value == 1 else kwargs['base_velocity']
    adapter.correct = correct
    try:
        yield
    finally:
        if existed:
            adapter.correct = previous
        else:
            delattr(adapter, 'correct')


def _array(value):
    import torch
    if isinstance(value, torch.Tensor):
        value=value.detach().cpu()
        if value.dtype==torch.bfloat16:
            value=value.float()  # numpy has no native BF16 storage
        return value.numpy().copy()
    return np.array(value, copy=True)


def _signature(value):
    import torch
    if isinstance(value, torch.Tensor):
        a = _array(value)
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(a.tobytes()).hexdigest())
    if isinstance(value, dict) or hasattr(value, 'items'):
        return {k:_signature(v) for k,v in value.items()}
    return str(type(value))


def _rng():
    import torch
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()


def _restore(state):
    import torch
    random.setstate(state[0]); np.random.set_state(state[1])
    torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])


def _seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _channels(wrapper):
    rows=[]
    for key in wrapper.robot['action'].modality_keys:
        spec=wrapper.modality_config['action'][key]
        rows.extend(f'{key}[{i}]' for i in range(spec['end']-spec['start']))
    if len(rows)!=23:
        raise ValueError('actual physical channel layout is not 23D')
    return rows


def _call(wrapper, original, obs, *, value=None, capture=False):
    """One complete actual TE act; preserve methods even when native fails."""
    import torch
    from .spatial_diagnostics import capture_spatial, capture_image_layout
    from contextlib import nullcontext
    policy=wrapper.policy
    adapter=policy.model.action_head.kinematic_spatial
    old_get=policy.get_action
    old_model_get=policy.model.get_action
    old_randn=torch.randn
    chunks=[]; traces=[]; noise=[]; signatures=[]
    def randn(*args,**kwargs):
        out=old_randn(*args,**kwargs);noise.append(_array(out));return out
    def sign_model(*args,**kwargs):
        signatures.append(_signature(kwargs if kwargs else args[0]))
        return old_model_get(*args,**kwargs)
    def get(*args,**kwargs):
        if capture:
            with capture_spatial(adapter) as trace, capture_image_layout() as layout:
                result=old_get(*args,**kwargs)
            traces.append((trace,layout))
        else:
            result=old_get(*args,**kwargs)
        target=result[0]
        chunks.append(np.concatenate([_array(target[k]) for k in wrapper.robot['action'].modality_keys],axis=-1))
        return result
    policy.get_action=get;policy.model.get_action=sign_model;torch.randn=randn
    try:
        with residual_lambda(adapter,value) if value is not None else nullcontext():
            torch.cuda.synchronize();start=time.perf_counter()
            action=original(copy.deepcopy(obs)).clone()
            torch.cuda.synchronize();seconds=time.perf_counter()-start
    finally:
        policy.get_action=old_get;policy.model.get_action=old_model_get;torch.randn=old_randn
    return dict(action=_array(action), chunks=chunks, traces=traces, noise=noise,
                signatures=signatures, seconds=seconds, post_rng=_rng())


def _noise_ids(result):
    return [hashlib.sha256(a.tobytes()).hexdigest() for a in result['noise']]


def install(wrapper, output, checkpoint_sha, mode):
    if mode not in MODES:
        raise ValueError('unknown isolated residual diagnostic mode')
    original=wrapper.act
    connection='connection-'+uuid.uuid4().hex
    root=Path(output)/connection
    count=0
    captures=0
    def act(incoming):
        nonlocal count,captures
        import torch
        from .spatial_runtime import observation_sha, summarize
        from .spatial_diagnostics import save_capture
        obs=dict(incoming);identity=obs.pop(KEY,None)
        # Explicit paired requests are also accepted by the isolated rollout
        # service before consumers start, avoiding a second model deployment.
        if mode=='paired' or identity is not None:
            if count or not identity or identity.get('source_episode_id') not in (8182,8187,8188):
                raise ValueError('paired mode requires one explicit preselected real observation')
            seed=identity.get('seed')
            if type(seed) is not int or seed not in (42,43,44):
                raise ValueError('registered independent paired noise seeds are 42,43,44')
            request_id=identity.get('request_id','')
            if not request_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in request_id):
                raise ValueError('explicit diagnostic request_id required; not a workbench job')
            root_pair=Path(output)/request_id
            root_pair.mkdir(parents=True,exist_ok=False)
            count+=1
            original(copy.deepcopy(obs));wrapper.reset()
            _seed(seed);initial=_rng()
            results={}
            for label,value,capture in [('native',None,False),('lambda1',1,True),('lambda0',0,True)]:
                wrapper.reset();_restore(initial)
                results[label]=_call(wrapper,original,obs,value=value,capture=capture)
            native,one,zero=(results[k] for k in ('native','lambda1','lambda0'))
            exact=(native['action'].dtype==one['action'].dtype and np.array_equal(native['action'],one['action'])
                and len(native['chunks'])==len(one['chunks'])
                and all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(native['chunks'],one['chunks'])))
            same_inputs=all(r['signatures']==native['signatures'] for r in results.values())
            same_noise=all(_noise_ids(r)==_noise_ids(native) for r in results.values())
            same_rng=all(torch.equal(r['post_rng'][2],native['post_rng'][2]) and all(torch.equal(a,b) for a,b in zip(r['post_rng'][3],native['post_rng'][3])) for r in results.values())
            ident=dict(identity,checkpoint_sha256=checkpoint_sha,observation_sha256=observation_sha(obs),
                       protocol='v102-residual-paired-v1',kind='direct_websocket_diagnostic_request')
            np.savez_compressed(root_pair/'raw_observation.npz',**obs)
            arrays={}
            for label,result in results.items():
                arrays[label+'_first_action']=result['action']
                for i,chunk in enumerate(result['chunks']):arrays[f'{label}_physical_chunk{i}']=chunk
                for i,noise in enumerate(result['noise']):arrays[f'{label}_initial_noise{i}']=noise
            np.savez_compressed(root_pair/'physical_chunks.npz',**arrays)
            np.savez_compressed(root_pair/'initial_rng.npz',torch=initial[2].cpu().numpy(),
                **{f'cuda{i}':s.cpu().numpy() for i,s in enumerate(initial[3])})
            node_names=[str(k)+':'+str(n) for k,n in wrapper.policy.processor.geometry_provider.nodes]+['global']
            receipts={}
            for label,result in results.items():
                calls=[]
                for i,(trace,layouts) in enumerate(result['traces']):
                    sha=save_capture(root_pair/f'{label}-call{i}.npz',trace,layouts,identity=dict(ident,lambda_value=int(label[-1]),decision_id='restore-first',native_call=i),node_names=node_names)
                    calls.append(dict(capture_sha256=sha,context_max_abs_error=trace['attention']['context_max_abs_error'],
                        flow_times=[_array(x['time']).tolist() for x in trace['flow']],
                        effective_delta_max=[float(np.abs(x['effective_delta']).max()) for x in trace['flow']]))
                receipts[label]=dict(seconds=result['seconds'],native_calls=len(result['chunks']),noise_sha256=_noise_ids(result),calls=calls)
            diff=one['chunks'][0]-zero['chunks'][0]
            receipt=dict(identity=ident,channel_order=_channels(wrapper),native_lambda1_bitwise_equal=exact,
                actual_native_inputs_identical=same_inputs,actual_initial_noises_identical=same_noise,
                torch_cuda_post_rng_equal=same_rng,results=receipts,
                native_wire_action_dtype=str(native['action'].dtype),
                lambda1_wire_action_dtype=str(one['action'].dtype),
                native_lambda1_max_abs_error=float(np.abs(native['action']-one['action']).max()),
                first_action_difference=(one['action']-zero['action']).tolist(),
                physical_chunk_difference_max_per_channel=np.abs(diff).max(axis=tuple(range(diff.ndim-1))).tolist(),
                normalized_flow_not_physical=True,unit_limit_check=None,
                note='lambda0 retains native DiT of this trained V0.1 model; not Train021. No executed physical displacement inferred.')
            (root_pair/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            if not(exact and same_inputs and same_noise and same_rng):
                raise ValueError('real paired equality/input/noise/RNG gate failed: '+str(root_pair))
            return torch.from_numpy(one['action'])
        value=int(mode[-1]);tick=count;count+=1
        # Fixed sparse ticks are labelled as such, never guessed event labels.
        # They can be joined to actual simulator progress afterwards. No bag
        # state, mask or privileged metric is given to the policy.
        chosen=tick in (0,60,180,360,720) and captures<5
        adapter=wrapper.policy.model.action_head.kinematic_spatial
        if chosen:
            root.mkdir(parents=True,exist_ok=True)
            initial=_rng()
            normal_state=copy.deepcopy({k:getattr(wrapper,k) for k in ('batch_size','action_buffer','sequence_indices','sequence_lengths','num_active_sequences','step_counter')})
            plain=_call(wrapper,original,obs,value=value,capture=False)
            for k,v in normal_state.items():setattr(wrapper,k,copy.deepcopy(v))
            _restore(initial)
            measured=_call(wrapper,original,obs,value=value,capture=True)
            if not np.array_equal(plain['action'],measured['action']):
                raise ValueError('sparse trace changes actual rollout action')
            ident=dict(checkpoint_sha256=checkpoint_sha,connection_id=connection,decision_id=f'control-tick-{tick}',
                control_tick=tick,lambda_value=value,observation_sha256=observation_sha(obs),
                captured_epoch=time.time(),event='pre_registered_sparse_control_tick',
                unit_binding='join actual RGB/action hashes to the owning simulator job; not guessed')
            np.savez_compressed(root/f'tick{tick:04d}-raw.npz',**obs)
            for i,(trace,layouts) in enumerate(measured['traces']):
                names=[str(k)+':'+str(n) for k,n in wrapper.policy.processor.geometry_provider.nodes]+['global']
                sha=save_capture(root/f'tick{tick:04d}-call{i}.npz',trace,layouts,identity=ident,node_names=names)
                summary=summarize(root,f'tick{tick:04d}-{i}',trace,layouts,obs,wrapper)
                (root/f'tick{tick:04d}-call{i}.json').write_text(json.dumps(dict(identity=ident,summary=summary,capture_sha256=sha,
                    physical_action=measured['action'].tolist(),trace_action_error=0.0,noise_sha256=_noise_ids(measured)),indent=2)+'\n')
            captures+=1
            return torch.from_numpy(measured['action'])
        with residual_lambda(adapter,value):
            return original(obs)
    wrapper.act=act
