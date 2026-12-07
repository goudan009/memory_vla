"""Opt-in, request-bound V0.1 structural capture for a diagnostic service.

A tagged sample is independently fingerprinted on the simulator and server.
The tag is stripped before policy.act. Untagged calls take the original path.
No privileged simulator state enters model processing. No residual ablation.
Each connection keeps its own TE state. On the first tagged request, compare
the actual native action/chunks/RNG against the measured run before accepting.
"""
import copy
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

from .decision_binding import TAG, receive_tag, make_receipt
from .spatial_ablation import _call, _rng, _restore, _noise_ids, _channels
from .spatial_diagnostics import save_capture

MAX_SAMPLES = 96
MAX_NATIVE_CALLS = 4
TE_STATE = ('batch_size','action_buffer','sequence_indices','sequence_lengths',
            'num_active_sequences','step_counter')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def install(wrapper, output, checkpoint_sha):
    import torch
    original = wrapper.act
    connection = 'connection-' + uuid.uuid4().hex
    root = Path(output) / connection
    seen = set()
    parity_verified = False

    def act(incoming):
        nonlocal parity_verified
        if TAG not in incoming:
            return original(incoming)
        obs, request = receive_tag(incoming, checkpoint_sha256=checkpoint_sha)
        request_id = request['request_id']
        if request_id in seen or len(seen) >= MAX_SAMPLES:
            raise ValueError('duplicate or excessive diagnostic request')
        seen.add(request_id)
        path = root / request_id
        path.mkdir(parents=True, exist_ok=False)
        # The archived raw arrays are the exact independently hashed wire
        # payload, not preprocessed pixels or a screenshot of a video.
        raw = path / 'raw_observation.npz'
        np.savez_compressed(raw, **obs)
        parity = None
        if not parity_verified:
            initial = _rng()
            state = copy.deepcopy({k:getattr(wrapper,k) for k in TE_STATE})
            plain = _call(wrapper, original, obs, capture=False)
            for k,v in state.items():
                setattr(wrapper,k,copy.deepcopy(v))
            _restore(initial)
            measured = _call(wrapper, original, obs, capture=True)
            parity = dict(
                action_equal=plain['action'].dtype==measured['action'].dtype and np.array_equal(plain['action'],measured['action']),
                chunks_equal=len(plain['chunks'])==len(measured['chunks']) and all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(plain['chunks'],measured['chunks'])),
                inputs_equal=plain['signatures']==measured['signatures'],
                noise_equal=_noise_ids(plain)==_noise_ids(measured),
                torch_rng_equal=torch.equal(plain['post_rng'][2],measured['post_rng'][2]),
                cuda_rng_equal=len(plain['post_rng'][3])==len(measured['post_rng'][3]) and all(torch.equal(a,b) for a,b in zip(plain['post_rng'][3],measured['post_rng'][3])),
                numpy_rng_equal=plain['post_rng'][1][0]==measured['post_rng'][1][0] and np.array_equal(plain['post_rng'][1][1],measured['post_rng'][1][1]) and plain['post_rng'][1][2:]==measured['post_rng'][1][2:],
                python_rng_equal=plain['post_rng'][0]==measured['post_rng'][0],
            )
            if not all(parity.values()):
                _write_json(path/'parity_failure.json',parity)
                raise ValueError('diagnostic hooks changed native inference')
            parity_verified = True
        else:
            measured = _call(wrapper, original, obs, capture=True)
        n = len(measured['traces'])
        if n != len(measured['chunks']) or n > MAX_NATIVE_CALLS:
            raise ValueError('actual native call count does not match capture')
        # TE can reuse buffered actions without a native model call. Such a
        # tick has a valid executed action but no new attention/flow tensor.
        if n == 0:
            _write_json(path/'no_native_call.json',dict(request=request,reason='TE buffer reuse; no fresh model output'))
            return torch.from_numpy(measured['action'])
        nodes = [str(k)+':'+str(v) for k,v in wrapper.policy.processor.geometry_provider.nodes]+['global']
        chunks = path/'physical_chunks.npz'
        np.savez_compressed(chunks,**{f'call{i}':a for i,a in enumerate(measured['chunks'])})
        receipts=[]
        for i,(trace,layouts) in enumerate(measured['traces']):
            cap = path/f'call{i}.npz'
            ident = dict(request['identity'], connection_id=connection,
                         decision_id=request_id, observation_sha256=request['observation_sha256'],
                         native_call=i)
            sha = save_capture(cap,trace,layouts,identity=ident,node_names=nodes)
            receipt = make_receipt(request,measured['action'],sha,connection_id=connection)
            receipt.update(native_call=i,raw_sha256=_sha(raw),physical_chunks_sha256=_sha(chunks),
                           channel_order=_channels(wrapper),noise_sha256=_noise_ids(measured),
                           first_capture_parity=parity)
            _write_json(path/f'call{i}.json',receipt)
            receipts.append(receipt)
        _write_json(path/'complete.json',dict(request=request,connection_id=connection,
                   native_calls=n,raw_sha256=_sha(raw),physical_chunks_sha256=_sha(chunks)))
        return torch.from_numpy(measured['action'])

    wrapper.act=act
