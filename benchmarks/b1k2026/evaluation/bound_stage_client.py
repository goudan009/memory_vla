"""Bind diagnostic metadata at the verified native client's actual pack boundary.

The native WebsocketPolicy.forward and client's action conversion are unchanged.
Only the selected wire messages acquire a uint8 tag. No extra policy call.
"""
from .decision_binding import TAG, make_tag

SCHEMA = 'bound-stage-diagnostic-v1'
STRIDE = 10
MAX_SAMPLES = 96
SOURCE_FILES = (
    'benchmarks/b1k2026/evaluation/bound_stage_client.py',
    'benchmarks/b1k2026/evaluation/decision_binding.py',
)


def tagged_forward(policy, original, observation, identity, record_event, *args, **kwargs):
    client = policy.policy
    if (client is None or client._action_chunk_size != 0 or client._allow_reconnect
            or client._chunk_requests_supported or client._action_chunk is not None):
        raise ValueError('bound diagnostic requires native unchunked, non-reconnecting client')
    packer = client._packer
    used = False

    class BoundPacker:
        def pack(self, request):
            nonlocal used
            if used or TAG in request:
                raise ValueError('ambiguous or already tagged wire request')
            wire, evidence = make_tag(request, identity)
            encoded = packer.pack(wire)
            # Independent client evidence immediately before the actual send.
            record_event('decision_observation', request=evidence)
            used = True
            return encoded

        def __getattr__(self, name):
            return getattr(packer, name)

    client._packer = BoundPacker()
    try:
        result = original(observation, *args, **kwargs)
    finally:
        client._packer = packer
    if not used:
        record_event('decision_skipped', reason='native policy reused cached action; no wire request')
    return result
