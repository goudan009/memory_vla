"""CPU evidence harness, NOT rollout: real archive, exact installed function ASTs.

The only fake boundary is an in-memory WebSocket object and a policy stub
returning the already archived actual post-TE action. No sockets, simulator,
model, GPU, production hooks or historical trace modifications are used.
"""
import __future__
import ast
import asyncio
from copy import deepcopy
import functools
import hashlib
import http
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types

import msgpack
import numpy as np
import torch as th
import websockets
import websockets.asyncio.server as _server

from benchmarks.b1k2026.evaluation.decision_binding import (
    TAG, action_signature, fingerprint, make_receipt, make_tag, receive_tag,
    validate_execution,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BEHAVIOR = Path('/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval')
UPSTREAM = Path('/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_namespace(path, names):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    selected += [n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    ns = dict(globals(), logger=logging.getLogger('v113-probe'), deepcopy=deepcopy,
              ACTION_CHUNK_REQUEST_KEY='__action_chunk_size__')
    exec(compile(ast.Module(body=sorted(selected, key=lambda n: n.lineno), type_ignores=[]),
                 str(path), 'exec', flags=__future__.annotations.compiler_flag), ns)
    return ns


def main():
    assert not th.cuda.is_initialized()
    installed = [BEHAVIOR/'policies.py', BEHAVIOR/'utils/network_utils.py', BEHAVIOR/'evaluator.py',
                 UPSTREAM/'gr00t/policy/websocket_b1k_server.py']
    net = code_namespace(installed[1], {'WebsocketClientPolicy', 'pack_data', 'unpack_data',
                                      'Packer', 'packb', 'unpackb', 'Unpacker'})
    server_ns = code_namespace(installed[3], {'WebsocketPolicyServer', 'pack_array', 'unpack_array',
                                            'Packer', 'packb', 'unpackb', 'Unpacker'})
    policy_ns = code_namespace(installed[0], {'WebsocketPolicy'})
    policy_ns['WebsocketClientPolicy'] = net['WebsocketClientPolicy']
    evaluator_tree = ast.parse(installed[2].read_text())
    batch_fn = next(n for n in ast.walk(evaluator_tree) if isinstance(n, ast.FunctionDef) and n.name == '_batch_obs')
    batch_ns = {'th': th}
    exec(compile(ast.Module(body=[batch_fn], type_ignores=[]), str(installed[2]), 'exec'), batch_ns)
    Client, Policy = net['WebsocketClientPolicy'], policy_ns['WebsocketPolicy']
    Server = server_ns['WebsocketPolicyServer']
    publication = json.loads((ROOT/'reports/workbench/diagnostics-v112/publication.json').read_text())
    cloud = json.loads((ROOT/'reports/workbench/diagnostics-v112/audit.json').read_text())
    results = []
    for source in publication['rows']:
        terminal = source['row']
        for frame in source['decisions']:
            raw_path, receipt_path = ROOT/frame['raw'], ROOT/frame['receipt']
            assert sha(raw_path) == frame['raw_sha256'] and sha(receipt_path) == frame['receipt_sha256']
            receipt = json.loads(receipt_path.read_text())
            with np.load(raw_path, allow_pickle=False) as z:
                obs = {k: z[k].copy() for k in z.files}
            # Exact installed _batch_obs, on CPU representations of the real
            # saved per-env fields. This reconstructs shape, not physics.
            state = types.SimpleNamespace(obs={k: th.from_numpy(v[0].copy()) for k,v in obs.items()})
            batch = batch_ns['_batch_obs'](types.SimpleNamespace(instance_eval_states=[state]))
            assert fingerprint(batch) == fingerprint(obs)
            ident = dict(job_id=source['job_id'], unit_id=source['unit_id'],
                attempt=terminal['attempt'], attempt_index=terminal['attempt_index'],
                seed=source['seed'], source_episode_id=source['source_episode_id'],
                checkpoint_sha256=source['identity']['checkpoint_sha256'], control_tick=frame['tick'])
            tagged, request = make_tag(batch, ident)
            actual_action = np.asarray(receipt['physical_action'])
            assert actual_action.dtype.kind == 'f'
            seen = []
            class ReplayPolicy:
                def act(self, incoming):
                    clean, received = receive_tag(incoming, checkpoint_sha256=ident['checkpoint_sha256'])
                    assert TAG not in clean and fingerprint(clean) == fingerprint(obs)
                    assert received == request
                    seen.append(received)
                    # Archived post-TE action only; no model call or predicted chunk.
                    return th.from_numpy(actual_action.copy())
            class AsyncWebSocket:
                remote_address = ('isolated-memory', 0)
                def __init__(self, payload): self.payload=payload; self.sent=[]; self.used=False
                async def send(self, payload): self.sent.append(payload)
                async def recv(self):
                    if self.used: raise websockets.ConnectionClosedOK(None, None)
                    self.used=True
                    return self.payload
            class MemoryTransport:
                def send(self, payload):
                    ws = AsyncWebSocket(payload)
                    asyncio.run(Server(ReplayPolicy())._handler(ws))
                    assert len(ws.sent) == 2  # real metadata frame + real action envelope
                    self.response=ws.sent[1]
                def recv(self): return self.response
            policy = Policy(host=None, port=None, action_chunk_size=0)
            policy.policy = Client(host='isolated-memory', port=0, action_chunk_size=0)
            policy.policy._ws = MemoryTransport()  # never _wait_for_server/connect
            returned = policy.forward(tagged)
            assert returned.dtype == th.float32 and len(seen) == 1
            assert action_signature(returned) == action_signature(actual_action)
            assert not th.cuda.is_initialized()
            result = dict(job_id=source['job_id'], unit_id=source['unit_id'], source=source['source_episode_id'],
                tick=frame['tick'], identity=ident, request_id=request['request_id'],
                archived_raw_sha256=sha(raw_path), fields=request['fields'],
                observation_sha256=request['observation_sha256'], tag_dtype=tagged[TAG].dtype.str,
                tag_shape=list(tagged[TAG].shape), returned_action=action_signature(returned),
                request_ids_equal=seen[0]['request_id']==request['request_id'],
                tag_stripped_before_stub=True, cpu_mock_transport=True)
            if frame['tick'] == 0:
                # A tag added before batching becomes (1,N); contract correctly
                # rejects it. Integrate make_tag after _batch_obs, before forward.
                bad = dict(tagged); bad[TAG] = tagged[TAG][None, :]
                try: receive_tag(bad, checkpoint_sha256=ident['checkpoint_sha256'])
                except ValueError as exc: result['prebatch_tag_rejected']=str(exc)
                else: raise AssertionError('unexpected 2D tag acceptance')
                cap_path = ROOT/frame['capture']
                joined = make_receipt(request, actual_action, sha(cap_path), connection_id=receipt['identity']['connection_id'])
                trace = ROOT/next(k for k in publication['original_files_unchanged'] if
                    k.endswith('.jsonl') and source['unit_id'] in k)
                try: validate_execution(joined, trace, terminal, job_id=source['job_id'],
                    checkpoint_sha256=ident['checkpoint_sha256'], capture_path=cap_path)
                except ValueError as exc:
                    assert 'independent decision_observation' in str(exc)
                    result['historical_promotion_rejected']=str(exc)
                else: raise AssertionError('historical trace incorrectly certified')
            results.append(result)
    # Cloud fixture aliasing repro, without any edit to its module or assertions.
    spec=importlib.util.spec_from_file_location('cloud_contract_tests',ROOT/'tests/test_b1k2026_decision_binding.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='v113-fixture-alias-') as td:
        _,_,rows,_,write,verify=module.fixture(Path(td))
        shared = rows[2]['action'] is rows[3]['action'] is rows[5]['action'] is rows[6]['action']
        assert shared
        rows[6]['action'][0]=1.; write()
        try: verify()
        except ValueError as exc: alias_error=str(exc)
        assert alias_error == 'model action mismatch'
    versions = dict(python=sys.executable, torch=th.__version__, msgpack=msgpack.__version__,
        msgpack_file=msgpack.__file__, websockets=websockets.__version__, websockets_file=websockets.__file__,
        numpy=np.__version__, cuda_initialized=th.cuda.is_initialized())
    evidence = dict(mode='CPU exact installed AST + actual msgpack + in-memory mock transport; NOT live inference/rollout',
        versions=versions, source_sha256={str(p):sha(p) for p in installed}, decisions=len(results),
        rows=results, cloud_test_failure=dict(shared_action_list=shared,actual_message=alias_error),
        caveats=['No production wiring yet', 'historical observations not promoted to new contract',
                 'request_id/tag are CPU diagnostic evidence only, never backfilled into original traces'])
    (OUT/'wire-contract.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(decisions=len(results),real_states=len(publication['rows']),versions=versions,
                         all_cpu_transport_passed=True,cloud_fixture_alias_error=alias_error),ensure_ascii=False))


if __name__ == '__main__': main()
